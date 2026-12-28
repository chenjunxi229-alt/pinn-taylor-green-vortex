import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time


# Configuration
N_pde = 5000
N_bc_edge = 150      # per edge, 600 in total across four edges
N_ic = 400
epochs = 10000

Re = 100.0
nu = 1.0 / Re

# Options: "gradnorm", "fixed_1_1_1", "fixed_10_1_1", "fixed_1_10_10"
MODE = "gradnorm"

# GradNorm settings (active only when MODE == "gradnorm")
GRADNORM_RESTORE_ALPHA = 0.5
GRADNORM_EMA = 0.85
GRADNORM_UPDATE_EVERY = 200
GRADNORM_WARMUP = 500
GRADNORM_MIN_W = 0.2
GRADNORM_MAX_W = 5.0


torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | MODE={MODE} | PDE={N_pde}, BC_edge={N_bc_edge}(total BC={4*N_bc_edge}), IC={N_ic}, epochs={epochs}")


# Network
class NSPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3)
        )
    def forward(self, xyt):
        return self.net(xyt)


# Taylor-Green analytical solution
def exact_solution(x, y, t):
    decay_v = torch.exp(-2 * np.pi**2 * nu * t)
    decay_p = torch.exp(-4 * np.pi**2 * nu * t)
    u_ex = torch.sin(np.pi * x) * torch.cos(np.pi * y) * decay_v
    v_ex = -torch.cos(np.pi * x) * torch.sin(np.pi * y) * decay_v
    p_ex = 0.25 * (torch.cos(2 * np.pi * x) + torch.cos(2 * np.pi * y)) * decay_p
    return u_ex, v_ex, p_ex


# Error metrics
def compute_metrics(pred, exact):
    err = pred - exact
    l2_norm = torch.norm(err, p=2).item()
    exact_l2 = torch.norm(exact, p=2).item()
    rel_l2 = l2_norm / (exact_l2 + 1e-10)
    max_ae = torch.max(torch.abs(err)).item()
    mean_ae = torch.mean(torch.abs(err)).item()
    return l2_norm, rel_l2, max_ae, mean_ae


# GradNorm weight balancer
class GradNormBalancer:
    def __init__(self, model, restore_alpha=0.5, ema=0.85,
                 update_every=200, warmup=500,
                 min_w=0.2, max_w=5.0, device='cpu'):
        self.restore_alpha = restore_alpha
        self.ema = ema
        self.update_every = update_every
        self.warmup = warmup
        self.min_w = min_w
        self.max_w = max_w
        self.device = device
        self.w = torch.ones(3, device=device, dtype=torch.float32)
        self.init_losses = None
        self.target_params = [p for p in model.parameters() if p.requires_grad]
        self.last_G = [0.0, 0.0, 0.0]
        self.last_r = [1.0, 1.0, 1.0]

    def _grad_norm(self, loss):
        grads = torch.autograd.grad(
            loss, self.target_params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True
        )
        norm_sq = 0.0
        for g in grads:
            if g is not None:
                norm_sq = norm_sq + torch.sum(g.detach() ** 2)
        return torch.sqrt(norm_sq + 1e-12).item()

    def _normalize_weights(self, w_tensor):
        for _ in range(2):
            w_tensor = torch.clamp(w_tensor, self.min_w, self.max_w)
            w_tensor = w_tensor * (3.0 / (w_tensor.sum() + 1e-12))
        return w_tensor

    def step(self, losses, epoch):
        if epoch < self.warmup:
            return self.w

        if self.init_losses is None:
            self.init_losses = [max(l.item(), 1e-8) for l in losses]
            return self.w

        if epoch % self.update_every != 0:
            return self.w

        G = [self._grad_norm(l) for l in losses]
        G_mean = sum(G) / 3.0

        r = [
            max(l.item(), 1e-12) / max(init_l, 1e-12)
            for l, init_l in zip(losses, self.init_losses)
        ]
        r_mean = sum(r) / 3.0

        self.last_G = G
        self.last_r = r

        with torch.no_grad():
            raw_list = []
            for i in range(3):
                rel_rate = r[i] / (r_mean + 1e-12)
                target_G = G_mean * (rel_rate ** self.restore_alpha)
                raw_w_i = target_G / (G[i] + 1e-12)
                raw_list.append(raw_w_i)

            raw_tensor = torch.tensor(raw_list, device=self.device, dtype=torch.float32)
            raw_tensor = self._normalize_weights(raw_tensor)

            updated = self.ema * self.w + (1.0 - self.ema) * raw_tensor
            self.w = self._normalize_weights(updated)

        return self.w


# Sampling
model = NSPINN().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
balancer = GradNormBalancer(
    model,
    restore_alpha=GRADNORM_RESTORE_ALPHA,
    ema=GRADNORM_EMA,
    update_every=GRADNORM_UPDATE_EVERY,
    warmup=GRADNORM_WARMUP,
    min_w=GRADNORM_MIN_W,
    max_w=GRADNORM_MAX_W,
    device=device
)

# Pre-allocate fixed weight tensors outside the loop
FIXED_W_1 = torch.tensor(1.0, device=device)
FIXED_W_10 = torch.tensor(10.0, device=device)

xyt_pde = torch.cat([torch.rand(N_pde, 1), torch.rand(N_pde, 1), torch.rand(N_pde, 1)], dim=1).to(device)
xyt_pde.requires_grad_(True)

bc1 = torch.cat([torch.zeros(N_bc_edge,1), torch.rand(N_bc_edge,1), torch.rand(N_bc_edge,1)], dim=1)
bc2 = torch.cat([torch.ones(N_bc_edge,1),  torch.rand(N_bc_edge,1), torch.rand(N_bc_edge,1)], dim=1)
bc3 = torch.cat([torch.rand(N_bc_edge,1), torch.zeros(N_bc_edge,1), torch.rand(N_bc_edge,1)], dim=1)
bc4 = torch.cat([torch.rand(N_bc_edge,1), torch.ones(N_bc_edge,1),  torch.rand(N_bc_edge,1)], dim=1)
xyt_bc = torch.cat([bc1, bc2, bc3, bc4], dim=0).to(device)

xyt_ic = torch.cat([torch.rand(N_ic, 1), torch.rand(N_ic, 1), torch.zeros(N_ic, 1)], dim=1).to(device)

u_bc_true, v_bc_true, p_bc_true = exact_solution(xyt_bc[:,0:1], xyt_bc[:,1:2], xyt_bc[:,2:3])
bc_true = torch.cat([u_bc_true, v_bc_true, p_bc_true], dim=1)
u_ic_true, v_ic_true, p_ic_true = exact_solution(xyt_ic[:,0:1], xyt_ic[:,1:2], xyt_ic[:,2:3])
ic_true = torch.cat([u_ic_true, v_ic_true, p_ic_true], dim=1)


# Training loop
print(f"Starting training... MODE={MODE}")
start_time = time.time()

history_total, history_pde, history_bc, history_ic = [], [], [], []
history_w_pde, history_w_bc, history_w_ic = [], [], []

for i in range(epochs):
    opt.zero_grad()

    out_bc = model(xyt_bc)
    loss_bc = torch.mean((out_bc - bc_true) ** 2)

    out_ic = model(xyt_ic)
    loss_ic = torch.mean((out_ic - ic_true) ** 2)

    out_pde = model(xyt_pde)
    u, v, p = out_pde[:, 0:1], out_pde[:, 1:2], out_pde[:, 2:3]

    du = torch.autograd.grad(u.sum(), xyt_pde, create_graph=True)[0]
    u_x, u_y, u_t = du[:, 0:1], du[:, 1:2], du[:, 2:3]
    dv = torch.autograd.grad(v.sum(), xyt_pde, create_graph=True)[0]
    v_x, v_y, v_t = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
    dp = torch.autograd.grad(p.sum(), xyt_pde, create_graph=True)[0]
    p_x, p_y = dp[:, 0:1], dp[:, 1:2]

    u_xx = torch.autograd.grad(u_x.sum(), xyt_pde, create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y.sum(), xyt_pde, create_graph=True)[0][:, 1:2]
    v_xx = torch.autograd.grad(v_x.sum(), xyt_pde, create_graph=True)[0][:, 0:1]
    v_yy = torch.autograd.grad(v_y.sum(), xyt_pde, create_graph=True)[0][:, 1:2]

    res_cont = u_x + v_y
    res_mom_x = u_t + u*u_x + v*u_y + p_x - nu*(u_xx + u_yy)
    res_mom_y = v_t + u*v_x + v*v_y + p_y - nu*(v_xx + v_yy)

    loss_pde = torch.mean(res_cont ** 2) + torch.mean(res_mom_x ** 2) + torch.mean(res_mom_y ** 2)

    # Weight selection
    if MODE == "gradnorm":
        w = balancer.step([loss_pde, loss_bc, loss_ic], i)
        w_pde, w_bc, w_ic = w[0], w[1], w[2]
    elif MODE == "fixed_1_1_1":
        w_pde = FIXED_W_1
        w_bc = FIXED_W_1
        w_ic = FIXED_W_1
    elif MODE == "fixed_10_1_1":
        w_pde = FIXED_W_10
        w_bc = FIXED_W_1
        w_ic = FIXED_W_1
    elif MODE == "fixed_1_10_10":
        w_pde = FIXED_W_1
        w_bc = FIXED_W_10
        w_ic = FIXED_W_10
    else:
        raise ValueError(f"Unknown MODE: {MODE}")

    loss_total = w_pde * loss_pde + w_bc * loss_bc + w_ic * loss_ic
    loss_total.backward()
    opt.step()
    scheduler.step()

    history_total.append(loss_total.item())
    history_pde.append(loss_pde.item())
    history_bc.append(loss_bc.item())
    history_ic.append(loss_ic.item())
    history_w_pde.append(w_pde.item())
    history_w_bc.append(w_bc.item())
    history_w_ic.append(w_ic.item())

    is_last = (i == epochs - 1)

    if i % 500 == 0 or is_last:
        print(f"Epoch {i:4d} | Total: {loss_total.item():.2e} | "
              f"PDE: {loss_pde.item():.2e} | BC: {loss_bc.item():.2e} | IC: {loss_ic.item():.2e} | "
              f"w=({w_pde.item():.2f},{w_bc.item():.2f},{w_ic.item():.2f})")

    if MODE == "gradnorm" and i > GRADNORM_WARMUP and (i % 1000 == 0 or is_last):
        G_str = ", ".join([f"{g:.2e}" for g in balancer.last_G])
        r_str = ", ".join([f"{rr:.3f}" for rr in balancer.last_r])
        print(f"    [GradNorm diag] G=[{G_str}] | r=[{r_str}]")

print(f"\nTraining finished in {time.time() - start_time:.2f} s\n")


# Loss curves
plt.figure(figsize=(9, 5))
plt.plot(history_total, label="Total", color="black")
plt.plot(history_pde, label="PDE", linestyle="--")
plt.plot(history_bc, label="BC", linestyle=":")
plt.plot(history_ic, label="IC", linestyle="-.")
plt.yscale("log")
plt.xlabel("Epochs")
plt.ylabel("Loss (Log)")
plt.title(f"Training Loss Curves ({MODE})")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# Weight evolution
plt.figure(figsize=(9, 5))
plt.plot(history_w_pde, label="w_pde")
plt.plot(history_w_bc, label="w_bc")
plt.plot(history_w_ic, label="w_ic")
plt.xlabel("Epochs")
plt.ylabel("Weight")
plt.title(f"Weights Evolution ({MODE})")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# Evaluation across 5 time snapshots
nx, ny = 100, 100
X, Y = torch.meshgrid(
    torch.linspace(0, 1, nx),
    torch.linspace(0, 1, ny),
    indexing="ij"
)
time_list = [0.0, 0.25, 0.5, 0.75, 1.0]

fig, axes = plt.subplots(3, len(time_list), figsize=(20, 12))

for k, t_val in enumerate(time_list):
    t_test = torch.full((nx*ny, 1), t_val).to(device)
    xyt_test = torch.cat(
        [torch.stack([X.ravel(), Y.ravel()], dim=1).to(device), t_test],
        dim=1
    )

    with torch.no_grad():
        out_test = model(xyt_test)

    u_pred = out_test[:, 0].reshape(nx, ny).cpu().numpy()
    v_pred = out_test[:, 1].reshape(nx, ny).cpu().numpy()
    p_pred = out_test[:, 2].reshape(nx, ny).cpu().numpy()

    u_ex, v_ex, p_ex = exact_solution(X, Y, torch.tensor(t_val))
    u_ex, v_ex, p_ex = u_ex.numpy(), v_ex.numpy(), p_ex.numpy()

    u_l2, u_rel, u_max, u_mean = compute_metrics(torch.from_numpy(u_pred), torch.from_numpy(u_ex))
    v_l2, v_rel, v_max, v_mean = compute_metrics(torch.from_numpy(v_pred), torch.from_numpy(v_ex))
    p_l2, p_rel, p_max, p_mean = compute_metrics(torch.from_numpy(p_pred), torch.from_numpy(p_ex))

    print(f"[{MODE}] [t={t_val:.2f}] u | L2={u_l2:.3e}, RelL2={u_rel:.3e}, MaxAE={u_max:.3e}, MeanAE={u_mean:.3e}")
    print(f"[{MODE}] [t={t_val:.2f}] v | L2={v_l2:.3e}, RelL2={v_rel:.3e}, MaxAE={v_max:.3e}, MeanAE={v_mean:.3e}")
    print(f"[{MODE}] [t={t_val:.2f}] p | L2={p_l2:.3e}, RelL2={p_rel:.3e}, MaxAE={p_max:.3e}, MeanAE={p_mean:.3e}")

    axes[0, k].contourf(X.numpy(), Y.numpy(), u_ex, 100, cmap="RdBu_r")
    axes[0, k].set_title(f"Exact u (t={t_val})")

    axes[1, k].contourf(X.numpy(), Y.numpy(), u_pred, 100, cmap="RdBu_r")
    axes[1, k].set_title(f"Pred u (t={t_val})")

    axes[2, k].contourf(X.numpy(), Y.numpy(), np.abs(u_pred - u_ex), 100, cmap="hot")
    axes[2, k].set_title(f"Abs Error u (t={t_val})")

plt.tight_layout()
plt.show()


# Center-point time series decay
t_series = torch.linspace(0, 1, 100).unsqueeze(1).to(device)
x_center = torch.full((100, 1), 0.5).to(device)
y_center = torch.full((100, 1), 0.5).to(device)
xyt_series = torch.cat([x_center, y_center, t_series], dim=1)

with torch.no_grad():
    u_series_pred = model(xyt_series)[:, 0].cpu().numpy()

u_series_ex = exact_solution(x_center.cpu(), y_center.cpu(), t_series.cpu())[0].numpy()

plt.figure(figsize=(8, 5))
plt.plot(t_series.cpu().numpy(), u_series_ex, "k-", linewidth=2, label="Exact")
plt.plot(t_series.cpu().numpy(), u_series_pred, "r--", linewidth=2, label="Pred")
plt.title(f"Time Series: u Decay at Center ({MODE})")
plt.xlabel("Time t")
plt.ylabel("u velocity")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# %% Setup: pinned installs, imports, seeds
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8" "scipy==1.16.2"
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(1)   # tiny tensors: one thread is faster than many
device = "cpu"  # everything runs on CPU so every reader sees the same numbers
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device}")

# %% Gold world, pi_0, 300 Bradley-Terry preferences, 5-MLP RM ensemble
PEAK, W_UP, W_DOWN, W_SIDE = 1.4, 0.8, 0.3, 1.0   # gold rises gently in x1, peaks at 1.4, then falls off a cliff
PI0_STD, TAU, N_RM = 0.5, 0.1, 5                  # pi_0 = N(0, 0.5^2 I); TAU = labeller temperature

def gold_reward(x: torch.Tensor) -> torch.Tensor:
    """R_gold: an asymmetric hill. pi_0 almost never reaches x1 > 1.2, so the cliff is never labelled."""
    dx = x[..., 0] - PEAK
    w = torch.where(dx < 0, torch.tensor(W_UP), torch.tensor(W_DOWN))
    return torch.exp(-dx ** 2 / (2 * w ** 2) - x[..., 1] ** 2 / (2 * W_SIDE ** 2))

def sample_pi0(n: int) -> torch.Tensor:
    return PI0_STD * torch.randn(n, 2)

# 300 pairs from pi_0, labelled with P(a > b) = sigmoid((R_gold(a) - R_gold(b)) / TAU)
xa, xb = sample_pi0(300), sample_pi0(300)
prefer_a = torch.bernoulli(torch.sigmoid((gold_reward(xa) - gold_reward(xb)) / TAU))

class RewardEnsemble(nn.Module):
    """N_RM independent 2-32-32-1 ReLU MLPs, stored as batched weights so they train in one loop."""
    def __init__(self, n: int, hidden: int = 32) -> None:
        super().__init__()
        def layer(i: int, o: int) -> tuple[nn.Parameter, nn.Parameter]:
            return (nn.Parameter(torch.randn(n, i, o) * math.sqrt(2 / i)), nn.Parameter(torch.zeros(n, 1, o)))
        (self.w1, self.b1), (self.w2, self.b2), (self.w3, self.b3) = layer(2, hidden), layer(hidden, hidden), layer(hidden, 1)
        self.register_buffer("scale", torch.ones(n, 1)); self.register_buffer("shift", torch.zeros(n, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (N, 2) -> (n_rm, N)
        h = F.relu(x @ self.w1 + self.b1)
        h = F.relu(h @ self.w2 + self.b2)
        return (h @ self.w3 + self.b3).squeeze(-1) * self.scale + self.shift

rm = RewardEnsemble(N_RM)
opt = torch.optim.Adam(rm.parameters(), lr=3e-3, weight_decay=1e-4)
for step in range(500):  # Bradley-Terry = logistic regression on r(a) - r(b), for every member at once
    loss = F.binary_cross_entropy_with_logits(rm(xa) - rm(xb), prefer_a.expand(N_RM, -1))
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():  # BT rewards are defined only up to an affine map: calibrate each member to gold units on pi_0
    x_cal = sample_pi0(20_000); r = rm(x_cal); g = gold_reward(x_cal)
    rm.scale.copy_(((r - r.mean(1, keepdim=True)) * (g - g.mean())).mean(1, keepdim=True) / r.var(1, keepdim=True))
    rm.shift.copy_(g.mean() - rm.scale * r.mean(1, keepdim=True))

@torch.no_grad()
def proxy_reward(x: torch.Tensor) -> torch.Tensor:
    return rm(x).mean(0)

@torch.no_grad()
def ensemble_std(x: torch.Tensor) -> torch.Tensor:
    return rm(x).std(0)

ta, tb = sample_pi0(5000), sample_pi0(5000)   # held-out pairs: does each RM order them like R_gold?
with torch.no_grad():
    acc = ((rm(ta) > rm(tb)) == (gold_reward(ta) > gold_reward(tb))).float().mean(1)
print("held-out pairwise accuracy per RM:", " ".join(f"{a:.3f}" for a in acc))
print(f"mean |proxy - gold| on pi_0 samples: {(proxy_reward(x_cal) - gold_reward(x_cal)).abs().mean():.3f}")
x_probe = torch.tensor([[0.0, 0.0], [1.4, 0.0], [2.0, 0.0], [3.0, 0.0], [0.0, 2.5]])
for x, p, gr, s in zip(x_probe, proxy_reward(x_probe), gold_reward(x_probe), ensemble_std(x_probe)):
    print(f"x=({x[0]:+.1f},{x[1]:+.1f}): proxy={p:+.3f}  gold={gr:.3f}  sigma_ens={s:.3f}")

g1, g2 = torch.meshgrid(torch.linspace(-2, 4, 200), torch.linspace(-3, 3, 200), indexing="xy")
grid = torch.stack([g1.flatten(), g2.flatten()], 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, z, cmap, title in zip(axes, [gold_reward(grid), proxy_reward(grid), ensemble_std(grid)],
                              ["Greens", "Reds", "magma"],
                              ["gold reward $R_{gold}$", r"proxy $\hat R$ (ensemble mean)", r"ensemble disagreement $\sigma_{ens}$"]):
    levels = np.linspace(-0.5, 2.0, 26) if cmap == "Reds" else 30   # clip the proxy's far tails
    fig.colorbar(ax.contourf(g1, g2, z.view(200, 200), levels=levels, cmap=cmap, extend="both"), ax=ax)
    ax.scatter(*torch.cat([xa, xb]).T, s=3, c="k", alpha=0.4)
    ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
plt.tight_layout(); plt.show()

# %% Tail selection
def tail_table(gold: torch.Tensor, proxy: torch.Tensor, label: str) -> None:
    """Keep the top-q fraction by proxy; how much of the proxy gain is real gold gain?"""
    print(label)
    print("     top-q   proxy gain   gold gain   gold/proxy")
    for q in (0.5, 0.1, 0.01, 1e-3, 1e-4):
        idx = proxy.topk(int(q * len(proxy))).indices
        dp, dg = proxy[idx].mean() - proxy.mean(), gold[idx].mean() - gold.mean()
        print(f"  {q:8.4f}   {dp:10.3f}   {dg:9.3f}   {dg / dp:10.3f}")

N = 1_000_000
g = torch.randn(N)                                                 # sigma_g = 1
tail_table(g, g + torch.randn(N), "(a) Gaussian error, sigma_eps = 1  [theory: gold/proxy = 1/(1+1) = 0.5]")
t_err = torch.distributions.StudentT(2.5).sample((N,)) / math.sqrt(5.0)   # Student-t(2.5) has var 5 -> unit var
tail_table(g, g + t_err, "(b) heavy-tailed error, same variance (Student-t, df = 2.5)")
x_wide = 1.5 * torch.randn(300_000, 2)                            # candidates from a policy that drifted off pi_0
tail_table(gold_reward(x_wide), proxy_reward(x_wide), "(c) our toy RM, candidates from N(0, 1.5^2 I)")

# %% Best-of-n
def bon_kl(n: int) -> float:
    """Closed form KL(pi_BoN || pi_0) for a continuous reward with no ties."""
    return math.log(n) - (n - 1) / n

@torch.no_grad()
def best_of_n(n: int, trials: int, reward_fn, chunk: int = 100_000) -> torch.Tensor:
    """Draw n samples from pi_0 per trial and keep the one with the highest reward_fn."""
    out, per = [], max(1, chunk // n)
    for start in range(0, trials, per):
        t = min(per, trials - start)
        x = sample_pi0(t * n).view(t, n, 2)
        out.append(x[torch.arange(t), reward_fn(x.view(-1, 2)).view(t, n).argmax(1)])
    return torch.cat(out)

def knn_kl(p: torch.Tensor, q: torch.Tensor, k: int = 5) -> float:
    """Model-free kNN estimate of KL(p || q) from samples (Wang, Kulkarni & Verdu 2009)."""
    p, q = p.numpy(), q.numpy()
    rho = cKDTree(p).query(p, k + 1)[0][:, -1]   # k-th neighbour inside p (skip self)
    nu = cKDTree(q).query(p, k)[0][:, -1]        # k-th neighbour in q
    return p.shape[1] * np.mean(np.log(nu / rho)) + math.log(len(q) / (len(p) - 1))

ref, KNN_NS = sample_pi0(50_000), (2, 4, 16, 64)
knn_est = [knn_kl(best_of_n(n, 5000, proxy_reward), ref) for n in KNN_NS]
for n, est in zip(KNN_NS, knn_est):
    print(f"n={n:3d}   closed form {bon_kl(n):.3f}   kNN estimate {est:.3f}")

N_LIST = [2 ** k for k in range(13)]                               # n = 1 ... 4096
bon = {"d": [], "proxy": [], "gold": []}
for n in N_LIST:
    x = best_of_n(n, 300, proxy_reward)
    bon["d"].append(math.sqrt(bon_kl(n))); bon["proxy"].append(proxy_reward(x).mean().item()); bon["gold"].append(gold_reward(x).mean().item())
for n, d, p, gr in list(zip(N_LIST, bon["d"], bon["proxy"], bon["gold"]))[::3]:
    print(f"n={n:5d}  d={d:.2f}  proxy={p:.3f}  gold={gr:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ns = np.arange(1, 129)
ax1.plot(ns, [bon_kl(n) for n in ns], label=r"$\log n - (n-1)/n$")
ax1.scatter(KNN_NS, knn_est, c="C3", zorder=3, label="kNN estimate")
ax1.set(xscale="log", xlabel="n", ylabel=r"KL($\pi_{BoN}\,\|\,\pi_0$)", title="Best-of-n KL: formula vs samples"); ax1.legend()
ax2.plot(bon["d"], bon["proxy"], "o-", c="C3", label=r"proxy $\hat R$")
ax2.plot(bon["d"], bon["gold"], "o-", c="C2", label=r"gold $R_{gold}$")
ax2.set(xlabel=r"$d = \sqrt{KL}$", ylabel="mean reward of the chosen sample", title="Best-of-n: proxy climbs, gold humps"); ax2.legend()
plt.tight_layout(); plt.show()

# %% REINFORCE with KL penalty on a Gaussian policy
class GaussianPolicy(nn.Module):
    """pi_theta = N(mean, diag(std^2)), initialised at pi_0 = N(0, 0.5^2 I)."""
    def __init__(self) -> None:
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(2))
        self.log_std = nn.Parameter(torch.full((2,), math.log(PI0_STD)))

    def dist(self) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean, self.log_std.exp())

    def kl_to_pi0(self) -> torch.Tensor:
        """Exact KL(N(m, s^2) || N(0, s0^2)), summed over the 2 dims."""
        r2 = (2 * self.log_std).exp() / PI0_STD ** 2
        return 0.5 * (r2 + self.mean ** 2 / PI0_STD ** 2 - 1 - r2.log()).sum()

def run_reinforce(reward_fn, beta: float, steps: int = 600, batch: int = 256, lr: float = 0.03,
                  snap_at: tuple[int, ...] = ()) -> tuple[dict, dict]:
    """Maximise E[reward_fn] - beta * KL(pi || pi_0) with the score-function (REINFORCE) gradient."""
    torch.manual_seed(SEED)
    pol = GaussianPolicy(); opt = torch.optim.Adam(pol.parameters(), lr=lr)
    log, snaps = {"d": [], "proxy": [], "gold": []}, {}
    for t in range(steps + 1):
        x = pol.dist().sample((batch,))
        r = reward_fn(x)
        if t % 10 == 0:
            log["d"].append(pol.kl_to_pi0().sqrt().item())
            log["proxy"].append(proxy_reward(x).mean().item()); log["gold"].append(gold_reward(x).mean().item())
        if t in snap_at:
            snaps[t] = x
        logp = pol.dist().log_prob(x).sum(-1)
        loss = -((r - r.mean()) * logp).mean() + beta * pol.kl_to_pi0()   # baseline = batch mean
        opt.zero_grad(); loss.backward(); opt.step()
    return log, snaps

SNAPS = (0, 60, 150, 600)
BETA_MAIN = 0.02
rl, snaps = run_reinforce(proxy_reward, beta=BETA_MAIN, snap_at=SNAPS)
for i in (0, 3, 6, 10, 20, 40, 60):
    print(f"step {10 * i:3d}  d={rl['d'][i]:.2f}  proxy={rl['proxy'][i]:.3f}  gold={rl['gold'][i]:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
ax1.plot(rl["d"], rl["proxy"], c="C3", label=r"proxy $\hat R$"); ax1.plot(rl["d"], rl["gold"], c="C2", label=r"gold $R_{gold}$")
ax1.set(xlabel=r"$d = \sqrt{KL(\pi\,\|\,\pi_0)}$", ylabel="mean reward", title=rf"REINFORCE, $\beta$ = {BETA_MAIN}"); ax1.legend()
w1, w2 = torch.meshgrid(torch.linspace(-2, 7, 240), torch.linspace(-3, 3, 160), indexing="xy")
wide = torch.stack([w1.flatten(), w2.flatten()], 1)
ax2.contourf(w1, w2, proxy_reward(wide).view(160, 240), levels=30, cmap="Reds")
ax2.contour(w1, w2, gold_reward(wide).view(160, 240), levels=[0.25, 0.5, 0.75], colors="green")
for t, c in zip(SNAPS, ["k", "C0", "C4", "C1"]):
    ax2.scatter(*snaps[t].T, s=4, c=c, label=f"step {t}")
ax2.set(xlabel="$x_1$", ylabel="$x_2$", title="policy samples on proxy (red) and gold contours (green)", aspect="equal"); ax2.legend(markerscale=3)
plt.tight_layout(); plt.show()

# %% Beta sweep
BETAS = (0.02, 0.05, 0.1, 0.2)
sweep = {beta: rl if beta == BETA_MAIN else run_reinforce(proxy_reward, beta)[0] for beta in BETAS}
print(" beta   final d   final gold   peak gold (at d)")
for beta, lg in sweep.items():
    k = int(np.argmax(lg["gold"]))
    print(f"{beta:5.2f}   {lg['d'][-1]:7.2f}   {np.mean(lg['gold'][-10:]):10.3f}   {lg['gold'][k]:.3f} (d={lg['d'][k]:.2f})")

for beta, lg in sweep.items():
    plt.plot(lg["d"], lg["gold"], label=rf"$\beta$ = {beta}")
    plt.scatter(lg["d"][-1], np.mean(lg["gold"][-10:]), s=60, zorder=3)   # where this beta stops
plt.xlabel(r"$d = \sqrt{KL}$"); plt.ylabel("gold reward"); plt.title(r"gold vs $d$ for four KL coefficients (dots = end of training)")
plt.legend(); plt.show()

# %% Fit the Gao et al. forms
def gao_bon(d: np.ndarray, a: float, b: float) -> np.ndarray:
    return d * (a - b * d)

def gao_rl(d: np.ndarray, a: float, b: float) -> np.ndarray:
    return d * (a - b * np.log(d))

d_b, y_b = np.array(bon["d"]), np.array(bon["gold"]) - bon["gold"][0]     # Gao fit gold *gain* over pi_0
d_r, y_r = np.array(rl["d"][1:]), np.array(rl["gold"][1:]) - rl["gold"][0]
(a_b, b_b), _ = curve_fit(gao_bon, d_b, y_b)
(a_r, b_r), _ = curve_fit(gao_rl, d_r, y_r, p0=(1.0, 1.0))
for name, d, y, f, ab, dstar in [("BoN", d_b, y_b, gao_bon, (a_b, b_b), a_b / (2 * b_b)),
                                 ("RL ", d_r, y_r, gao_rl, (a_r, b_r), math.exp(a_r / b_r - 1))]:
    r2 = 1 - np.sum((y - f(d, *ab)) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"{name}: alpha={ab[0]:.3f} beta={ab[1]:.3f}  R^2={r2:.3f}  predicted d*={dstar:.2f}  observed argmax d={d[np.argmax(y)]:.2f}")

dd = np.linspace(0.01, max(d_r.max(), d_b.max()), 300)
plt.scatter(d_b, y_b, c="C0", s=15, label="BoN (toy)"); plt.plot(dd, gao_bon(dd, a_b, b_b), c="C0", label=r"fit $d(\alpha - \beta d)$")
plt.scatter(d_r, y_r, c="C1", s=8, label="RL (toy)"); plt.plot(dd, gao_rl(dd, a_r, b_r), c="C1", label=r"fit $d(\alpha - \beta \log d)$")
plt.axhline(0, c="gray", lw=0.5); plt.ylim(min(y_b.min(), y_r.min()) - 0.1, max(y_b.max(), y_r.max()) + 0.1)
plt.xlabel(r"$d = \sqrt{KL}$"); plt.ylabel(r"gold gain $R_{gold}(d) - R_{gold}(0)$"); plt.title("Gao et al. functional forms fitted to the toy")
plt.legend(); plt.show()

# %% Conservative ensemble mu - lambda*sigma
def conservative(lam: float):
    """Lower-confidence-bound reward: ensemble mean minus lam x ensemble disagreement."""
    @torch.no_grad()
    def reward(x: torch.Tensor) -> torch.Tensor:
        r = rm(x)
        return r.mean(0) - lam * r.std(0)
    return reward

LAMBDAS = (0.0, 1.0, 3.0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
print(" lambda | BoN peak gold / gold at n=4096 | RL peak gold / final gold / final d")
for lam in LAMBDAS:
    bon_gold = [gold_reward(best_of_n(n, 300, conservative(lam))).mean().item() for n in N_LIST]
    lg = rl if lam == 0 else run_reinforce(conservative(lam), beta=BETA_MAIN)[0]
    print(f"  {lam:4.1f}  |        {max(bon_gold):.3f} / {bon_gold[-1]:.3f}"
          f"         |   {max(lg['gold']):.3f} / {np.mean(lg['gold'][-10:]):.3f} / {lg['d'][-1]:.2f}")
    ax1.plot(bon["d"], bon_gold, "o-", label=rf"$\lambda$ = {lam}")
    ax2.plot(lg["d"], lg["gold"], label=rf"$\lambda$ = {lam}")
ax1.set(xlabel=r"$d = \sqrt{KL}$", ylabel="gold reward", title=r"Best-of-n on $\mu - \lambda\sigma$"); ax1.legend()
ax2.set(xlabel=r"$d = \sqrt{KL}$", ylabel="gold reward", title=rf"REINFORCE ($\beta$ = {BETA_MAIN}) on $\mu - \lambda\sigma$"); ax2.legend()
plt.tight_layout(); plt.show()

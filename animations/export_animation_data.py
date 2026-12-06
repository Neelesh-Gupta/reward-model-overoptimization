"""Re-run cells 1-5 of reward_model_overoptimization.py and dump the real curves, fields and policy paths the Manim scenes animate.

Run from the repo root: python animations/export_animation_data.py  ->  animations/animation_data.json
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "reward_model_overoptimization.py").read_text(encoding="utf-8")
cells = src.split("\n# %%")
code = "\n# %%".join(cells[:5])                     # setup, gold world, tail selection, BoN, REINFORCE
code = "\n".join(l for l in code.splitlines() if not l.lstrip().startswith("%pip"))
ns: dict = {}
exec(compile(code, "reward_model_overoptimization.py", "exec"), ns)

torch, rm, proxy_reward, gold_reward = ns["torch"], ns["rm"], ns["proxy_reward"], ns["gold_reward"]
ensemble_std, GaussianPolicy, SEED = ns["ensemble_std"], ns["GaussianPolicy"], ns["SEED"]


def conservative(lam):
    @torch.no_grad()
    def reward(x):
        r = rm(x)
        return r.mean(0) - lam * r.std(0)
    return reward


def param_path(reward_fn, beta, steps=600, batch=256, lr=0.03):
    """Same loop as run_reinforce, but records the policy's mean/std every step."""
    torch.manual_seed(SEED)
    pol = GaussianPolicy(); opt = torch.optim.Adam(pol.parameters(), lr=lr)
    out = {"mean": [], "std": [], "d": [], "proxy": [], "gold": []}
    for t in range(steps + 1):
        x = pol.dist().sample((batch,))
        r = reward_fn(x)
        out["mean"].append(pol.mean.detach().tolist()); out["std"].append(pol.log_std.exp().detach().tolist())
        out["d"].append(pol.kl_to_pi0().sqrt().item())
        out["proxy"].append(proxy_reward(x).mean().item()); out["gold"].append(gold_reward(x).mean().item())
        logp = pol.dist().log_prob(x).sum(-1)
        loss = -((r - r.mean()) * logp).mean() + beta * pol.kl_to_pi0()
        opt.zero_grad(); loss.backward(); opt.step()
    return out


naive = param_path(proxy_reward, ns["BETA_MAIN"])
cons3 = param_path(conservative(3.0), ns["BETA_MAIN"])
assert abs(naive["d"][600] - ns["rl"]["d"][-1]) < 1e-6, "param_path must reproduce cell 5"

xs, ys = torch.linspace(-2, 7, 91), torch.linspace(-3, 3, 61)
g1, g2 = torch.meshgrid(xs, ys, indexing="xy")
grid = torch.stack([g1.flatten(), g2.flatten()], 1)
data = {
    "rl": ns["rl"], "bon": ns["bon"], "N_LIST": ns["N_LIST"],
    "naive_path": naive, "cons3_path": cons3,
    "grid": {"x": xs.tolist(), "y": ys.tolist(),
             "proxy": proxy_reward(grid).view(61, 91).tolist(),
             "gold": gold_reward(grid).view(61, 91).tolist(),
             "sigma": ensemble_std(grid).view(61, 91).tolist(),
             "cons3": conservative(3.0)(grid).view(61, 91).tolist()},
}
(ROOT / "animations" / "animation_data.json").write_text(json.dumps(data), encoding="utf-8")
print(f'naive final d {naive["d"][-1]:.2f} gold {naive["gold"][-1]:.3f} | '
      f'cons3 final d {cons3["d"][-1]:.2f} gold {cons3["gold"][-1]:.3f} mean {[round(v, 2) for v in cons3["mean"][-1]]}')
print("naive mean at 60/150/600:", [[round(v, 2) for v in naive["mean"][t]] for t in (60, 150, 600)])

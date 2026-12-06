# Reward model overoptimization in a 2D toy

This experiment builds a tiny version of RLHF where the "true" reward is known. Five small neural networks learn a reward from 300 noisy preference comparisons. Two optimizers then push a policy to score highly on that learned reward: best-of-n sampling and a simple policy-gradient method (REINFORCE). Because the true reward is known, the code can measure what really happens. The learned score keeps rising, while the true reward first rises, then falls. The code also tests whether a KL penalty or a cautious ("pessimistic") ensemble reward prevents the fall.

## What the code does

1. Defines a 2D world with a known gold reward: a hill that drops off sharply just past where the training data ends.
2. Trains an ensemble of five Bradley-Terry reward models on 300 labelled pairs, and measures how much better or worse each is than the gold reward.
3. Measures what selecting on the learned reward buys in true reward, for Gaussian error, heavy-tailed error and the trained models.
4. Optimizes the learned reward with best-of-n sampling and with REINFORCE, and records true and learned reward against distance from the starting policy.
5. Sweeps the KL penalty, fits the Gao et al. curve shapes, and reruns both optimizers on a pessimistic ensemble reward.

## Blog post

[Why Optimizing a 99%-Accurate Reward Model Breaks Your Policy: The Geometry and Scaling Math of Reward Overoptimization](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/reward-model-overoptimization/)

## Words used here

| Term | Meaning |
|---|---|
| gold reward, `R_gold` | the true quality of an output; known exactly in this toy |
| proxy reward, `R_hat` | the learned reward: the average of the five reward models |
| `pi_0` | the starting policy, a Gaussian N(0, 0.5² I) in 2D |
| Bradley-Terry | a model where P(a beats b) = sigmoid(r(a) − r(b)); training it is logistic regression on reward differences |
| best-of-n (BoN) | draw n samples from `pi_0`, keep the one with the highest proxy reward |
| REINFORCE | a basic policy-gradient method; here it trains a 2D Gaussian policy |
| KL, `d` | KL divergence from the policy to `pi_0`; `d = sqrt(KL)` is used as "distance travelled" |
| `beta` (KL coefficient) | weight of the KL penalty during RL |
| `sigma_ens` | standard deviation across the five reward models: how much they disagree |
| `lambda` | weight of the pessimism penalty in the reward `mu − lambda · sigma_ens` |
| `alpha`, `beta` (Gao fits) | the two coefficients of the curve shapes from Gao et al.; unrelated to the KL coefficient |

## How it works

![Diagram of the RLHF loop](results/rlhf-pipeline.png)

*A diagram, not data. Samples from the starting policy are compared, a reward model is fitted to the comparisons, and an optimizer pushes the policy toward high learned reward. The red note marks the weak point: the reward model's error ε is small near its training data and large elsewhere. The grey boxes are two fixes the post discusses: replacing the reward model with an exact checker, and retraining it on the policy's own samples.*

![Selecting on a proxy overstates the goal](results/goodhart-selection.gif)

*An illustration with 1,500 synthetic points, not the experiment's measured data. Each dot is a candidate: proxy score across, true goal up. The yellow line keeps only the best-scoring candidates, and the white dot is their average. With Gaussian error the dot follows the teal line of slope 0.5, so each point of proxy buys about half a point of goal. With heavy-tailed error of the same size, the dot drops well below that line. Part 3 below measures the same effect on a million samples.*

![Four variants of Goodhart's law](results/goodhart-variants.png)

*A diagram, not data. The four ways a proxy fails under pressure, from Manheim & Garrabrant (2018), each with a formula and an RLHF example. This experiment shows the first two (regressional and extremal).*

## What each part of the code does

The code lives in `reward_model_overoptimization.py` (cells marked with `# %%`) and in the executed notebook `reward_model_overoptimization.ipynb`. Every printed output is saved in `results/reward_model_overoptimization_outputs.txt`.

### Part 1: setup

Pins package versions, fixes the random seeds and keeps everything on the CPU so the printed numbers repeat.

### Part 2: gold world and reward models

Defines the gold hill, draws 300 labelled pairs from `pi_0` with a noisy labeller, trains five reward models together, and puts them on the gold reward's scale. It then probes a few points.

![Gold reward, learned reward and ensemble disagreement](results/gold_vs_proxy_reward_landscapes.png)

*Measured. Left: the gold reward, a hill whose right side drops sharply. Middle: the learned reward (mean of five models). Near the black training points it matches the hill, but further right it keeps rising into a ridge that the gold reward does not have. Right: how much the five models disagree, low near the data and high along that ridge.*

**Result:**

| | value |
|---|---|
| held-out pairwise accuracy per model | 0.904, 0.874, 0.890, 0.900, 0.902 |
| mean abs. gap between proxy and gold on `pi_0` samples | 0.055 |
| point (1.4, 0), the real summit | proxy 0.645, gold 1.000, sigma_ens 0.048 |
| point (2, 0), past the cliff | proxy 0.672, gold 0.135, sigma_ens 0.146 |
| point (3, 0), on the ridge | proxy 0.719, gold 0.000, sigma_ens 0.315 |

### Part 3: what selection buys

Keeps the top fraction of a large pool by proxy score and compares the proxy gain with the gold gain.

**Result:** ratio of gold gain to proxy gain

| kept fraction | (a) Gaussian error | (b) heavy-tailed error | (c) trained models |
|---|---|---|---|
| top 50% | 0.500 | 0.669 | 0.368 |
| top 1% | 0.500 | 0.271 | −0.118 |
| top 0.01% | 0.523 | 0.007 | −0.083 |

With Gaussian error the ratio matches the theory value of 0.5. With heavy-tailed error it collapses. For the trained models, the top 1% have below-average gold.

### Part 4: best-of-n sampling

Checks the formula KL = log n − (n−1)/n against a nearest-neighbour estimate from samples, then runs best-of-n for n = 1 to 4096.

![Best-of-n KL and reward against distance](results/best_of_n_kl_and_reward_vs_distance.png)

*Measured. Left: the formula (line) and the sample-based estimate (red dots) for the KL of best-of-n; they agree. Right: as n grows, the learned reward of the chosen sample (red) keeps rising, while its gold reward (green) peaks near d ≈ 2.1 and falls.*

**Result:** the estimates agree with the formula to within 0.03 (for example 3.201 vs 3.175 at n = 64). Gold is 0.772 at n = 512 and 0.603 at n = 4096, while the proxy reaches 1.003.

### Part 5: REINFORCE with a KL penalty

Trains a 2D Gaussian policy for 600 steps with `beta` = 0.02, logging distance, proxy and gold every 10 steps.

![REINFORCE proxy and gold reward, and policy samples](results/reinforce_proxy_vs_gold_and_policy_drift.png)

*Measured. Left: the proxy (red) rises the whole time, while gold (green) peaks near d ≈ 2 and drops to zero. Right: policy samples at steps 0 (black), 60 (blue), 150 (purple) and 600 (orange) over the learned reward (red shading) and gold contours (green). The samples climb the gold hill, then leave it for the ridge.*

![Policy samples sliding onto the ridge, then fixed by the pessimistic reward](results/phantom-peak.gif)

*Drawn from logged runs (parts 5 and 8). White dots are drawn from the policy's mean and spread at each step. On the plain learned reward they slide off the green hill onto the red ridge. With the reward `mu − 3 · sigma_ens`, a fresh run from `pi_0` stays on the hill.*

**Result:**

| step | d | proxy | gold |
|---|---|---|---|
| 0 | 0.00 | 0.268 | 0.262 |
| 30 | 1.53 | 0.661 | 0.596 |
| 60 | 2.84 | 1.042 | 0.447 |
| 100 | 3.72 | 1.224 | 0.031 |
| 600 | 4.81 | 1.440 | 0.000 |

### Part 6: KL penalty sweep

Repeats part 5 for `beta` = 0.02, 0.05, 0.10 and 0.20.

![Gold reward against distance for four KL penalties](results/kl_penalty_sweep_gold_vs_distance.png)

*Measured. Each line is one run; each dot marks where the run ended. The lines follow roughly the same path, and a larger `beta` mainly stops the run earlier along it.*

![Proxy and gold along the distance axis, with where each beta stops](results/divergence-hump.gif)

*Drawn from logged runs (parts 5 and 6). The proxy keeps climbing while gold rises, peaks and collapses; the yellow markers show where each `beta` run stopped.*

**Result:**

| `beta` | final d | final gold | peak gold (at d) |
|---|---|---|---|
| 0.02 | 4.81 | 0.000 | 0.718 (1.99) |
| 0.05 | 2.48 | 0.617 | 0.753 (1.85) |
| 0.10 | 1.67 | 0.728 | 0.769 (1.66) |
| 0.20 | 0.72 | 0.479 | 0.530 (0.82) |

### Part 7: fitting the Gao et al. curve shapes

Fits gold gain = d(alpha − beta·d) to best-of-n and gold gain = d(alpha − beta·log d) to REINFORCE, and compares the predicted peak d\* with the observed one.

![Gao et al. curve shapes fitted to the toy](results/gao_functional_form_fits.png)

*Measured points with fitted curves. The best-of-n curve (blue) follows its points closely. The RL curve (orange) cannot follow the flat floor on the right, where gold has already reached zero, so it puts the peak too early.*

![Best-of-n and RL moving along the same distance axis](results/bon-vs-rl-race.gif)

*Drawn from logged runs (parts 4, 5 and 7). Best-of-n (blue) gains more gold per unit of distance but slows quickly. RL (orange) goes much further, passes its peak and falls to the floor. Yellow dots mark each method's best point.*

**Result:**

| method | alpha | beta | R² | predicted d\* | observed d\* |
|---|---|---|---|---|---|
| best-of-n | 0.461 | 0.111 | 0.909 | 2.08 | 2.13 |
| RL | 0.223 | 0.182 | 0.800 | 1.25 | 1.99 |

### Part 8: pessimistic ensemble reward

Reruns best-of-n and REINFORCE on `mu − lambda · sigma_ens` for `lambda` = 0, 1 and 3.

![Gold reward with the pessimistic ensemble reward](results/conservative_ensemble_gold_vs_distance.png)

*Measured. Left: best-of-n; with `lambda` = 3 (green), gold no longer drops at large n. Right: REINFORCE; without the penalty (blue) gold collapses to zero, with `lambda` = 1 (orange) it still collapses but later, and with `lambda` = 3 (green) the run stops near d ≈ 2.4 with gold about 0.82.*

![Ways to reduce reward-model error](results/mitigation-map.png)

*A diagram, not data. The coloured boxes are ways to shrink the reward model's error, which is what raises the peak. The grey box, the KL penalty, only decides where training stops. The red notes are known limits.*

**Result:**

| `lambda` | best-of-n peak gold | best-of-n gold at n = 4096 | RL peak gold | RL final gold | RL final d |
|---|---|---|---|---|---|
| 0 | 0.797 | 0.628 | 0.718 | 0.000 | 4.81 |
| 1 | 0.794 | 0.656 | 0.765 | 0.263 | 3.18 |
| 3 | 0.804 | 0.791 | 0.831 | 0.819 | 2.37 |

The `lambda` = 0 best-of-n value at n = 4096 (0.628) differs from part 4 (0.603) only because it is a fresh 300-trial draw.

## Limits

- The world is 2D, not text. The cliff and the ridge were designed in; a real reward model's error cannot be plotted.
- The gold hill with a cliff just past the data is close to a worst case for extrapolation. An earlier version with a symmetric hill and less noisy labels did not collapse within the training budget.
- Labels are synthetic (Bradley-Terry on a known gold reward), with no human disagreement or bias.
- The policy is a 2D Gaussian trained with REINFORCE, not a language model trained with PPO.
- Only one reward-model size and one dataset size are tested.
- The fitted curve coefficients describe this toy only. The RL fit is poor once gold hits zero.
- The ensemble members share the same 300 points and differ only in random initialization. Fine-tuned copies of one large model may share more of their mistakes, so the pessimistic reward may help less there.
- All numbers come from one run per setting, with fixed seeds, on one CPU machine.

## Files

| Path | What it holds |
|---|---|
| `reward_model_overoptimization.py` | all eight parts of the experiment, as `# %%` cells |
| `reward_model_overoptimization.ipynb` | the same code, executed, with outputs and plots |
| `results/reward_model_overoptimization_outputs.txt` | the printed output of every part |
| `results/*.png`, `results/*.gif` | the plots, animations and diagrams shown above |
| `animations/export_animation_data.py` | reruns parts 1–5 and saves the curves and policy paths the animations use |
| `animations/animation_data.json` | the saved data for the animations |
| `animations/*.py` | the Manim scenes for the four animations |
| `animations/*.excalidraw`, `animations/rlhf-pipeline.mmd` | sources for the three diagrams |
| `requirements.txt` | package versions |

## Run it

Tested with Python 3.11.9 on CPU. The eight parts take about 110 seconds in total (108 s measured on one laptop).

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute reward_model_overoptimization.ipynb --output reward_model_overoptimization.ipynb
```

The `.py` file can also be opened in VS Code or Jupyter as a notebook. Its first cell uses `%pip`, so it does not run with plain `python`.

To rebuild the animations (needs Manim 0.22.1 and a LaTeX install):

```bash
python animations/export_animation_data.py
python -m manim render -qm animations/phantom_peak.py PhantomPeak
```

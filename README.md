# Genesis

**[Technical Note](TECHNICAL_NOTE.md)** — full methods, synthetic calibration, and human THINGS-fMRI results.

Combining representations from different physical or biological measurement systems — such as human cortical recordings and vision models — raises concrete mathematical and empirical problems: mismatched coordinate geometries can hide recoverable information, finite-sample debiasing can break covariance structure, dimensionality estimates can collapse under sampling noise, and joint representations can fail to beat simpler baselines under a fixed capacity budget.

This repository packages executable source-analysis diagnostics, exact finite-sample interventions, rational effective-rank bounds, and a bounded-capacity joint-representation probe with a dataset-agnostic pair-auditing CLI (`audit-pair`).

### Key verified results

- **Cross-representation retrieval:** A held-out ridge readout maps predicted cortical responses (`TRIBE` v2) to vision-model features (`DINOv2`) at **95.57% Top-1** across `768` queries (`16` same-origin candidates/query), demonstrating that divergent geometries still preserve recoverable identity.
- **Simultaneous debiasing and covariance restoration:** Least-squares residualization followed by symmetric whitening and recoloring enforces zero linear coupling to known controls ($Q^\top T = 0$) and a declared target covariance ($\frac{1}{n-1}T^\top T = D$) simultaneously to machine precision across **16 regenerated cohorts** ($n \in \{512, 768\}$), cutting full-source agreement SD by **37.4% / 42.9%** while measuring the mean-agreement trade-off (`python -m genesis_core construction`).
- **Certified finite-sample dimensionality bounds:** Exact rational arithmetic (no floating-point slack) certifies strict lower bounds on expected effective rank after sample centering, random trace normalization, and small-weight cutoffs — **$\ge 5.23$** for brain-derived and **$\ge 24.1$** for vision-model representations across the certified perturbation grid at $n = 4,096$ (`python -m genesis_core qualification`).
- **Bounded-capacity joint-representation probe (`joint_probe`):** Under a strict matched-capacity bottleneck of dimension $c$, an unsupervised consensus + disagreement representation (`Z_Tension`) passes all four synthetic calibration regimes (including null regimes where consensus or a second machine view suffices), and on public `THINGS-fMRI` (`720` concepts, `8,640` train + `100` OOD images) beats single-source and shuffled-disagreement controls (`+0.0408` vs fMRI, `+0.0227` vs `DINOv2`, `+0.0270` vs shuffled null, all $p = 0.00$) while trailing consensus baselines (`Consensus_Barycenter` `0.3287`, `Consensus_CCA` `0.3146`) and dual-machine controls (`DINOv2` + `OpenCLIP`/`SigLIP`: `0.4595`, OOD `R2@128 = 0.6781`) on static `THINGS` object norms.

![Paired neural-derived and vision-model features feed source analysis. Controlled constructions and numerical bounds inform the intended joint object, shown with dashed arrows as a research target.](docs/figures/approach.svg)

## Source correspondence

The first empirical question is whether information remains recoverable across the source geometries. We train a ridge-regression model to predict one source's features from the other. With training-standardized predictors $X$ and training-normalized targets $Y$, the model predicts held-out rows:

$$
K = \frac{XX^\top}{p}, \qquad \widehat{Y}_q = \frac{X_q X^\top}{p}(K + \alpha I)^{-1}Y.
$$

Here $p$ is the retained predictor count, $X_q$ contains the held-out predictors, and $\alpha$ is selected inside the training partition. The discovery study reached **95.57% Top-1** over `768` held-out image queries, each with `16` candidates from the same dataset-origin group (COCO, ImageNet, or Scene; distractors may include training images).

The [discovery readout](src/genesis_core/readout_discovery.py) and [matched-64-image readout](src/genesis_core/readout_matched.py) implement separate historical protocols. The `records` command reproduces all **330 saved matched-readout summary comparisons** from fold measurements.

## Controlling finite-sample coupling

Features with zero population linear correlation can still acquire linear coupling to control variables in a finite sample, and naive covariance restoration leaves that coupling intact. Given centered shared features $S \in \mathbb{R}^{n \times d}$ and centered controls $Q \in \mathbb{R}^{n \times k}$, we project out the linear component explained by $Q$ and then restore the declared diagonal covariance $D$:

$$
B = \arg\min_B \|S - QB\|_F^2, \qquad R = S - QB, \qquad C = \frac{R^\top R}{n-1}, \qquad T = R C^{-1/2} D^{1/2}.
$$

For full-column-rank $Q$ and positive-definite $C$ and $D$, this enforces $Q^\top T = 0$ and $\frac{1}{n-1}T^\top T = D$ together in exact arithmetic. Run `python -m genesis_core construction` to regenerate all **16 historical shared components** at $n = 512$ and $n = 768$:

![Two log-scale plots of all 16 regenerated cohorts: covariance correction leaves linear coupling, while removal plus correction brings both errors near floating-point precision.](docs/figures/construction.svg)

## Bounds over a parameter interval

For nonzero centered features with singular values $\sigma_i$, entropy effective rank is

$$
p_i = \frac{\sigma_i^2}{\sum_j \sigma_j^2}, \qquad r_{\mathrm{eff}} = \exp\!\left(-\sum_i p_i \log p_i\right).
$$

For the selected ideal marginal model, the [rational bound engine](src/genesis_core/entropy.py) accounts for sample centering, random trace normalization, and the small-weight cutoff at $n = 4,096$, establishing $\mathbb{E}[r_{\mathrm{eff}}(N_u)] \ge 5.23$ and $\mathbb{E}[r_{\mathrm{eff}}(M_u)] \ge 24.1$ uniformly over $|u| \le 1/4096$. The `qualification` command runs this bound, checks `2,048` saved interval leaves and `96` ridge bounds, and verifies singular-value enclosures across four saved center executions.

## Bounded-capacity joint-representation probe

The [joint_probe](src/genesis_core/joint_probe/) module tests whether an unsupervised joint representation $Z = [G, T]$ that explicitly retains both shared structure ($G$, regularized CCA average) and cross-source disagreement ($T$, PCA of singular-value-normalized canonical differences, bidirectional ridge residuals, and local anchor distance differences) outperforms matched-capacity controls (`N_only`, `M1_only`, `Consensus_CCA`, `Consensus_Barycenter`, `Concat_NM1`, `Z_G_only`, `Z_Tension_Shuffled`, `Z_LocalGate_Null`, and `SecondMachine_M1M2`):

| Benchmark | Outcome | Exact AUCC Comparison |
| :--- | :--- | :--- |
| **Synthetic Regime A** (consensus sufficient) | Null respected | `Consensus_CCA` `0.7445` > `Z_Tension` `0.6111` ($\Delta = -0.1334$, $p = 1.00$) |
| **Synthetic Regime B** (bio-unique signal) | Pass | `Z_Tension` `0.7167` > `Consensus_CCA` `0.6148` ($+0.1019$), `SecondMachine` `0.2546` ($+0.4621$, $p = 0.00$) |
| **Synthetic Regime C** (disagreement interaction) | Pass | `Z_Tension` `0.6777` beats every baseline and null (`+0.1178` vs `Concat_NM1`, `+0.2906` vs `CCA`, $p = 0.00$) |
| **Synthetic Regime D** (2nd-machine confound) | Null respected | `SecondMachine_M1M2` `0.7516` > `Z_Tension` `0.2447` ($\Delta = -0.5069$, $p = 1.00$) |
| **`THINGS-fMRI` Ventral** (`720` concepts, `8,640+100` imgs) | Negative vs controls (static THINGS) | `Z_Tension` (`0.2808`) beats `N_only` (`+0.0408`), `M1_only` (`+0.0227`), and `Z_Tension_Shuffled` (`+0.0270`, $p = 0.00$), but loses to `Consensus_Barycenter` (`0.3287`), `Consensus_CCA` (`0.3146`), `Z_LocalGate_Null` (`0.3152`), and `SecondMachine_M1M2` (`0.4595`, OOD `R2@128 = 0.6781`) |
| **`THINGS-fMRI` Early Visual** (anatomical control) | Behaves as expected | `N_only` drops `0.2399 -> 0.0718`; `Z_Tension` (`0.2197`) loses to `M1_only` (`0.2581`) |

Saved JSON receipts live in [src/genesis_core/data/joint_probe/](src/genesis_core/data/joint_probe/). Canary tests in [tests/test_joint_probe.py](tests/test_joint_probe.py) verify that target-row shuffling collapses held-out $R^2 < 0.05$, an injected target leak fails loudly ($R^2 > 0.90$), and over-capacity or non-finite outputs raise `ValueError`.

## Run the work

Python 3.11+. Tested with Python 3.12.10, NumPy 2.3.5, SciPy 1.16.2, and scikit-learn 1.8.0:

```sh
python -m pip install -e .
python verify.py
python -m genesis_core construction
python -m genesis_core records
python -m genesis_core qualification
python -m unittest discover -s tests -v
```

To regenerate the construction figure:

```sh
python -m pip install -e ".[figures]"
python examples/plot_construction.py
```

## Analyze your own matched arrays

### 1. Bounded-capacity pair audit (`audit-pair`)

Drop in any two paired representation matrices `A` and `B` (`.npy`, `.csv`, or `.tsv`) plus a paired target vector/matrix `Y` (and optional third-view control `C`) to run the full matched-capacity control suite, raw pair geometry (`linear_cka`, `rdm_spearman`, `knn15_jaccard`, bidirectional ridge residuals), and built-in leakage canary:

```sh
python -m genesis_core audit-pair \
  --a family_a.npy \
  --b family_b.npy \
  --y targets.npy \
  --name-a FamilyA --name-b FamilyB \
  --capacities 2,4,8,16,32 \
  --out receipt.json
```

Or in Python:

```python
from genesis_core.joint_probe import audit_pair

receipt = audit_pair(A, B, Y, C=optional_third_view, capacities=[4, 8, 16, 32], seed=42)
print(receipt["checks"]["summary_verdict"])
```

### 2. Descriptive geometry and nested discovery readout

```python
import numpy as np
from genesis_core.analysis import (
    cosine_distance, l2_rows, partial_rsa, spectral_metrics,
    neighborhood_overlap,
)

x = np.load("source.npy", allow_pickle=False)
y = np.load("target.npy", allow_pickle=False)
labels = np.load("categories.npy", allow_pickle=False)

dx = cosine_distance(l2_rows(x - x.mean(axis=0)))
dy = cosine_distance(l2_rows(y - y.mean(axis=0)))
print(partial_rsa(dx, dy, labels))
print(neighborhood_overlap(dx, dy, k=5))
print(spectral_metrics(x))
```

```sh
python -m genesis_core analysis --source source.npy --target target.npy --categories categories.npy
```

## Code and documentation map

| Path | Role |
|---|---|
| [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) | Full technical note: source audits, synthetic calibration, and human `THINGS-fMRI` results |
| [analysis.py](src/genesis_core/analysis.py) | Distances, spectral measures, neighborhood overlap, and trained readouts |
| [readout_matched.py](src/genesis_core/readout_matched.py) / [readout_discovery.py](src/genesis_core/readout_discovery.py) | Separate historical evaluation protocols |
| [charts.py](src/genesis_core/charts.py) | Bounded shared-feature construction |
| [intervention.py](src/genesis_core/intervention.py) | Linear debiasing and covariance restoration |
| [entropy.py](src/genesis_core/entropy.py) | Exact rational lower bounds on expected effective rank |
| [intervals.py](src/genesis_core/intervals.py) / [qualification.py](src/genesis_core/qualification.py) | Saved interval coverage and captured singular-value checks |
| [experiments.py](src/genesis_core/experiments.py) | Regenerate constructions and compare historical measurements |
| [joint_probe/constructors.py](src/genesis_core/joint_probe/constructors.py) | Unsupervised matched-capacity joint constructors and controls |
| [joint_probe/audit_pair.py](src/genesis_core/joint_probe/audit_pair.py) | Dataset-agnostic pair-auditing API, CLI, and leakage canaries |
| [joint_probe/synthetic.py](src/genesis_core/joint_probe/synthetic.py) / [things_eval.py](src/genesis_core/joint_probe/things_eval.py) | Four-regime synthetic calibration and `THINGS-fMRI` evaluation scripts |

## Provenance and license

[PROVENANCE.json](PROVENANCE.json) records the source snapshot and SHA-256 digests for all exported files; `python verify.py` verifies repository file integrity.

Licensed under [Apache 2.0](LICENSE). Third-party models, weights, and datasets retain their respective terms.

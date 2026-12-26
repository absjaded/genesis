# Closed-Loop Brain, Body, and Sensorimotor RNN Triad Study

On passive static images (`THINGS-fMRI`; see [`TECHNICAL_NOTE.md`](../../TECHNICAL_NOTE.md)), pairing two frozen vision models with no brain data beat every brain-paired method. This study moves the same matched-capacity, zero-target-leakage auditing harness to **closed-loop motor perturbations**, where internal motor state and physical limb motion separate cleanly.

We evaluate **364 rewarded macaque trials** (`NLB'21 Area2_Bump`, `DANDI:000127`: 193 active center-out reaches and 171 unexpected passive arm bumps; 65 somatosensory Area 2 neurons binned causally at 20 ms) alongside two non-neural views:
- **Body (`Proprio2Link`):** recorded proprioception enriched with planar 2-link arm inverse kinematics and inverse dynamics (`arm2link.py`).
- **RNN (`SensorimotorForwardRNN`):** a pure-NumPy recurrent dynamics model trained strictly out-of-fold on body-state sequences to predict next-step hand velocity and force (in-distribution test $R^2 = 0.792$; leave-2-directions-out OOD $R^2 = 0.333$; zero access to neural spikes or active/passive labels).

All constructors fit strictly on training folds with zero target access. Every run executes a label-shuffle leakage canary; all **19/19 canaries pass** (shuffled $R^2 \le 0.0010$). Full per-capacity curves, all 13 triad constructors, synthetic controls, and diagnostics are stored in [`receipt.json`](receipt.json) and plotted in [`figures/`](figures/).

---

## 1. Most Post-Onset Brain–RNN Alignment Is Shared Body Motion

Raw Brain–RNN similarity looks comparable to Brain–Body similarity after movement or bump onset (`[+20, +160] ms`). Residualizing out the `Body` view via out-of-fold ridge regression shows that roughly **90%** of that apparent neural alignment is mediated by shared physical kinematics rather than direct brain–model correspondence:

| Split & Window | Brain–Body CKA | Brain–RNN CKA | Residual CKA ($\perp$ Body) | Body-Mediated CKA |
| :--- | :---: | :---: | :---: | :---: |
| Post-onset `[+20, +160] ms` (in-dist.) | 0.299 | 0.266 | **0.020** | **92.4%** |
| Post-onset `[+20, +160] ms` (leave-2-dirs OOD) | 0.299 | 0.385 | **0.048** | **87.6%** |
| Early causal `[-100, +80] ms` | 0.252 | 0.214 | **0.179** | **16.4%** |

In the early causal window—before full post-bump kinematics dominate—only 16.4% of Brain–RNN CKA is body-mediated, and `Consensus_CCA(Brain, RNN)` reaches the highest causal future velocity+force score among neural-paired models (`0.5085` AUCC vs. `0.4300` Brain-only, `0.3857` RNN-only, `0.3168` Body-only, and `0.4721` Brain+Body CCA).

![Brain, body, and RNN alignment before and after removing body motion](figures/triad_concordance.png)

---

## 2. Area 2 Generalizes Across Unseen Directions Where Body Sensors and the RNN Collapse

Reversing the `THINGS-fMRI` pattern, biological Area 2 dominates active-vs-passive perturbation decoding—and is the only individual view that transfers to completely held-out movement directions (4 disjoint leave-2-directions-out folds, capacities $c \in \{2, 4, 8, 16, 32\}$):

| Representation | Post-Onset Active/Passive (in-dist.) | **Post-Onset OOD (leave-2-dirs)** | Causal Future Vel + Force (in-dist.) |
| :--- | :---: | :---: | :---: |
| **`Area2_only` (`Brain`)** | **0.7346** | **+0.4344** | 0.4300 |
| `Proprio2Link_only` (`Body`) | 0.3843 | -0.0209 | 0.3168 |
| `SecondView` (Body + Kinematics + Force) | 0.4731 | -0.1425 | **0.5155** |
| `RNN_only` (OOF hidden states) | 0.4505 | +0.0202 | 0.3857 |
| `Consensus_CCA` (Brain + Body / Brain + RNN) | 0.6182 / 0.6417 | 0.3765 / 0.2519 | 0.4721 / 0.5085 |
| `Z_Tension` (Brain + Body / Brain + RNN) | 0.5846 / 0.4731 | 0.3210 / 0.1982 | 0.4423 / 0.4689 |

- **Preparatory context before motion:** In the pre-onset window (`[-100, 0] ms`), `Proprio2Link_only` sits near zero (`0.0327`), while `Area2_only` already decodes task context (`0.4793`).
- **Linear OOD limit on dynamics:** On leave-2-directions-out causal future velocity+force prediction, every linear model fails on AUCC (`-0.1908` to `-0.5717`)—linear readouts do not extrapolate 2D force/velocity vectors across unseen reach directions.

![Decoding across unseen reach directions, time windows, and disagreement blocks](figures/area2_bump_controls.png)

---

## 3. Disagreement Probes: What Works and What Still Fails

Breaking equal-weighted `Z_Tension` into its four divergence blocks explains why it trailed consensus on pairwise Area 2 + Body tasks and clarifies the limits of unsupervised adaptive probes:

- **Block ablation (pairwise Brain + Body):** The `Proprio | Area2` residual carries zero active-vs-passive signal (`-0.0010`), and the aligned difference block $U_A - U_B$ is noisy (`0.0859 ± 0.2842`). Keeping only consensus plus the neural residual (`G_plus_ResA`, still unsupervised) beats `Consensus_CCA` on both post-onset active-vs-passive (`0.6312 ± 0.0411` vs. `0.6182 ± 0.1945`, cutting fold variance **4.7×**) and causal future dynamics (`0.4922` vs. `0.4721`), though it still trails `Area2_only` on active-vs-passive.
- **Unsupervised gating and adaptive allocation (`Z_Tension_Gated`, `Z_Adaptive`):** `Z_Adaptive` drops $U_A - U_B$, orthogonalizes remaining divergence blocks against consensus, and adapts the consensus split via train-only out-of-fold reliability. On pairwise `Exp 2b` OOD it improves over rigid `Z_Tension` (`0.3803` vs. `0.3210`, edging `Consensus_CCA` `0.3765`), and in the triad it achieves the top full-capacity $R^2$ at $c = 32$ across all three splits (`0.8998` in-dist., `0.6963` OOD, `0.6766` causal).
- **Honest negative on triad AUCC:** Despite leading at $c = 32$, `Z_Adaptive` still trails `Z_Tension` on triad AUCC in-distribution (`0.4367` vs. `0.4731`) and collapses on triad OOD AUCC (`0.0436` vs. `0.1982`) because small-capacity residual slots do not transfer across unseen directions.
- **Physics calibration controls (`arm2link.py`, 320 trials):** Both synthetic 2-link arm tasks behave as clean controls—`Consensus_CCA` wins on unperturbed reach velocity (`0.9449` vs. `0.8715`), and `Observer_only` wins on post-bump control error (`0.8374` vs. `0.4563`) because the efference-copy command reacts directly to the bump.

---

## 4. Finite-Sample Spectral RSA Diagnostics

Running [`src/genesis_core/spectral_rsa.py`](../../src/genesis_core/spectral_rsa.py) on the same 364 trials catches two finite-sample representation-geometry traps immediately:

- **Metric-choice hubness trap (Area 2):** Switching Area 2 spike rates from cosine to Euclidean distance inflates normalized vertex hubness $\eta$ nearly **50×** (`0.017 → 0.826`), flips vertex row-sum alignment (`+0.056 → -0.127`), and collapses full-sample RSA against `Proprio2Link` from **`0.252` to `0.019`**. *(Note: radial gain still helps linear ridge readouts, so `Z_Adaptive` flags high Euclidean hubness as a diagnostic rather than sphericalizing by default.)*
- **Balanced vs. unbalanced Partial RSA ($n = 360$):** All **10/10** balanced 8-direction checks stay strictly below the exact theoretical ceiling $K(n) = \frac{2}{n(n-3)}$. Under unbalanced partitions, absorbed Partial RSA energy jumps **72.7×** on Euclidean `Proprio2Link` ($\eta = 0.397$) and **82.5×** on Euclidean RNN hidden states ($\eta = 0.454$), versus **2.4×** on low-hubness cosine Area 2 ($\eta = 0.017$).

![Cosine versus Euclidean hubness and category-balance effects on RSA](figures/rsa_diagnostics.png)

---

## Reproduce

```sh
python -m genesis_core embodied-audit --out studies/sensorimotor_triad/receipt.json
python studies/sensorimotor_triad/plot.py
```

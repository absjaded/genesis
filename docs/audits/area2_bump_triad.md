# Case Study 2: 3-Way Brain / Body / Learned Sensorimotor RNN Audit on `NLB'21 Area2_Bump`

This closed-loop dynamic contrast audit tests whether body-state confounding and metric-choice hubness traps persist under active versus passive motor perturbations — evaluating cross-substrate representational compatibility rather than attempting to rescue `Z_Tension`.

This empirical case study applies the Genesis Core Engine (`audit_pair`, `audit_triad`, frozen audited baselines `Z_Tension_Gated` / `Z_Adaptive`, and supporting finite-sample `T3-A` diagnostics) to closed-loop macaque somatosensory cortex (`DANDI:000127`, `sub-Han_desc-train_behavior+ecephys.nwb`, **364 rewarded trials**: `193` active, `171` passive × `20` bins at `20 ms` across `[-100, +300] ms` × `65` Area 2 neurons) alongside a planar 2-link arm model and a **pure-NumPy self-supervised `SensorimotorForwardRNN`** (`hidden_dim=32`, full-sequence BPTT + Adam).

> **Zero target leakage:** All models and constructors fit strictly on training folds with zero access to downstream targets (`Y`) or `is_passive` labels. Every audit includes a label-shuffle canary check — all canaries passed (`shuffled R² ≤ 0.0010`).

---

## 1. Headline Findings (3-Way `Brain / Body / RNN` Concordance)

![3-Way Brain / Body / Learned Sensorimotor RNN Concordance](../figures/embodied_triad_concordance.png)

### Self-Supervised Sensorimotor Model Quality (`SensorimotorForwardRNN`)
Trained out-of-fold solely on proprioceptive/kinematic state sequences `[hand_pos, hand_vel, joint_ang, joint_vel]` to predict next-step (`+20 ms`) `[hand_vel, force]` (no spikes, no `is_passive` labels):

| Experiment | Window | OOF `train_dyn_r2` | OOF `test_dyn_r2` | `test_vel_r2` | `test_force_r2` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Exp 4a` (5-fold in-dist.)** | `[+20, +160] ms` | 0.8564 | **0.7924** | 0.9794 | 0.7259 |
| **`Exp 4b` (leave-2-dirs OOD)** | `[+20, +160] ms` | 0.8583 | **0.3329** | 0.9231 | 0.1014 |
| **`Exp 4c` (causal early)** | `[-100, +80] ms` | 0.8576 | **0.7955** | 0.9794 | 0.7295 |

### Body-Conditioned Partial Concordance (`Brain ⊥ Body` vs. `RNN ⊥ Body`)
Comparing raw pairwise alignment against alignment after out-of-fold ridge residualization on `Body` separates shared physical kinematics from direct brain–model correspondence:

| Experiment | `Brain–Body` CKA | `Brain–RNN` CKA | `Body–RNN` CKA | `Brain⊥Body ↔ RNN⊥Body` CKA | `RDM` (raw → res.) | Body-Mediated CKA Fraction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Exp 4a` (`[+20, +160] ms`, in-dist.)** | 0.299 | 0.266 | 0.253 | **0.020** | `0.125 → 0.004` | **92.4%** |
| **`Exp 4b` (`[+20, +160] ms`, OOD)** | 0.299 | 0.385 | 0.376 | **0.048** | `0.253 → 0.343` | **87.6%** |
| **`Exp 4c` (`[-100, +80] ms`, causal)** | 0.252 | 0.214 | 0.315 | **0.179** | `0.045 → 0.012` | **16.4%** |

- **Post-onset (`Exp 4a`, `Exp 4b`):** Raw `Brain–RNN` CKA looks comparable to `Brain–Body` (`0.266` / `0.385`), yet **87.6%–92.4%** vanishes once `Body` kinematics/inverse dynamics are residualized out.
- **Pre/early causal window (`Exp 4c`):** Only **16.4%** of `Brain–RNN` CKA is body-mediated (and `RDM Spearman` collapses from `0.045` to `0.012`), while **`Consensus_CCA(Brain, RNN)` reaches `0.5085`** — beating `Brain_only` (`0.4300`), `Body_only` (`0.3168`), `RNN_only` (`0.3857`), and `Consensus_CCA(Brain, Body)` (`0.4721`).

### 3-Way Matched-Capacity Readout (`AUCC`, `capacities = [2, 4, 8, 16, 32]`)

| Constructor | `Exp 4a` Active/Passive (in-dist.) | `Exp 4b` Active/Passive (OOD) | `Exp 4c` Causal Future Vel+Force |
| :--- | :---: | :---: | :---: |
| `Brain_only` (`Area 2`) | **0.7346 ± 0.1045** | **0.4344 ± 0.1259** | 0.4300 ± 0.0282 |
| `Body_only` (`Proprio2Link`) | 0.3843 ± 0.0277 | -0.0209 ± 0.1525 | 0.3168 ± 0.0125 |
| `RNN_only` (OOF hidden states) | 0.4505 ± 0.0558 | 0.0202 ± 0.2397 | 0.3857 ± 0.0225 |
| `Consensus_CCA_Brain_RNN` | 0.6417 ± 0.0467 | 0.2519 ± 0.2991 | **0.5085 ± 0.0307** |
| `Concat_Brain_RNN` | 0.5915 ± 0.0284 | 0.3281 ± 0.1845 | 0.4549 ± 0.0214 |
| `Concat_Brain_Body_RNN` | 0.6084 ± 0.0184 | 0.3330 ± 0.1119 | 0.4301 ± 0.0242 |
| `Consensus_CCA_BrainPlusBody_RNN` | 0.6297 ± 0.0464 | 0.2843 ± 0.1795 | 0.4266 ± 0.0199 |
| `Z_Tension_Brain_RNN` | 0.4731 ± 0.0310 | 0.1982 ± 0.2696 | 0.4689 ± 0.0294 |
| `Z_Tension_Gated_Brain_RNN` | 0.4870 ± 0.0467 | 0.1908 ± 0.3888 | 0.4564 ± 0.0105 |
| `Z_Adaptive_Brain_RNN` | 0.4367 ± 0.0463 | 0.0436 ± 0.3445 | 0.4614 ± 0.0195 |
| `Z_Tension_Shuffled_Brain_RNN` | 0.3886 ± 0.0671 | 0.0458 ± 0.3179 | 0.3865 ± 0.0391 |
| `Z_Tension_Gated_BrainPlusBody_RNN` | 0.4350 ± 0.0446 | 0.0647 ± 0.1541 | 0.2665 ± 0.0305 |
| `Z_Adaptive_BrainPlusBody_RNN` | 0.4366 ± 0.0343 | 0.0412 ± 0.1141 | 0.2790 ± 0.0302 |

At full capacity (`R²@32`), `Z_Adaptive_Brain_RNN` reaches the highest score of every model on `Exp 4a` (**`0.8998`** vs. `Z_Tension_Gated 0.8959`, `Z_Tension 0.8907`, `CCA 0.8870`), `Exp 4b OOD` (**`0.6963`** vs. `0.6850`/`0.6542`), and `Exp 4c` (**`0.6766`** vs. `0.6607`/`0.6680`). Leakage canaries passed on every triad split: `Exp 4a = -0.0010`, `Exp 4b = -0.0030`, `Exp 4c = -0.0233`.

---

## 2. Pairwise `Area 2 ↔ Body` Controls, OOD Collapse, and Block Ablation

![NLB'21 Area2_Bump OOD, Window Control, and Block Ablation](../figures/embodied_area2_bump.png)

- **Window & OOD separation (`Exp 2b`):** On strictly post-onset `[+20, +160] ms`, `Area2_only` scores `0.7346` in-dist. and **`0.4344` OOD (leave-2-dirs-out)**, while both non-neural views collapse OOD (`Proprio2Link_only = -0.0209`, `SecondView_Proprio2Link_Kinematic = -0.1425`; canary `-0.0268`). Pre-onset `[-100, 0] ms` preserves `Area2_only = 0.4793` vs. `Proprio2Link_only = 0.0327`.
- **Unsupervised OOF Gating (`Z_Tension_Gated`) & Adaptive Disagreement (`Z_Adaptive`):**
  - On the 4-block ablation, oracle `[G, ResA]` beats `G_only` (`CCA`) on both tasks (`0.6312 ± 0.0411` vs. `0.6182 ± 0.1945` on `Exp 2b_post`, **4.7× lower fold Std**; `0.4922` vs. `0.4721` on `Exp 2a`).
  - Pre-registered `Z_Tension_Gated` kept `R²@32` parity (`0.8693` vs. `0.8715` on `Exp 2b_post`; `0.6283` vs. `0.6195` on `Exp 2a`), edged `Z_Tension_Brain_RNN` on `Exp 4a` (`0.4870` vs. `0.4731`), and cut fold `Std` **2.8×** on `Exp 4c` (`0.0105` vs. `0.0294`), but scored *below* `Z_Tension_Full` on `AUCC` (`0.4806 ± 0.2764` vs. `0.5842 ± 0.0956` on `Exp 2b_post`; `0.4184 ± 0.0244` vs. `0.4402 ± 0.0267` on `Exp 2a`) because `mean_c_oof_top4` remained high (`0.664`/`0.540`/`0.826`), admitting noisy `Block_Coboundary`.
  - **`Z_Adaptive` (`AdaptiveTensionConstructor`)** drops `Block_Coboundary`, strictly orthogonalizes equally spectral-normalized `[ResA_perp, ResB_perp, RelDiff_perp]` against `G_orth = G[:, :min(8, cap)]`, adapts `frac_g ∈ [0.50, 0.75]` from train-only 3-fold OOF cross-view reliability, and records `T3-A` hubness (`eta_euc > 0.70`) while keeping radial gain intact for linear readouts:
    - **Synthetic `ORC-2` (4 worlds, `seeds=[201, 202]`, `caps=[4, 8, 16, 32]`, all canaries `≤ -0.0037`):** `Regime A` **`0.7296 ± 0.0099`** (`frac_g = 0.686`, **+0.0414** vs. `Z_Tension 0.6882`; `CCA 0.7874`), `Regime B` `0.7493 ± 0.0131` (`R²@32 = 0.9363 > Z_Tension 0.9350`; `CCA 0.6714`), `Regime C` **`0.7705 ± 0.0282`** (`R²@32 = 0.9188` vs. `Z_Tension 0.9213`; **`+0.4165`** vs. `CCA 0.3540`), `Regime D` `0.2881 ± 0.0269` (`R²@32 = 0.3179`).
    - **Real `Area2_Bump` (`Exp 2b` / `Exp 2a` / `OOD`, all canaries `≤ 0.0010`):** Recovers `Z_Tension_Gated`'s `AUCC` drop on `Exp 2b_post` (`0.5833 ± 0.0567`, **4.9× lower Std** than `Gated`, `R²@32 = 0.8746`) and `Exp 2a` (`0.4367 ± 0.0381`, `R²@32 = 0.6498`). On `Exp 2b OOD`, `Z_Adaptive` reaches **`0.3803 ± 0.1065`** (`R²@32 = 0.6452`) — **+0.0593** above rigid `Z_Tension` (`0.3210 ± 0.1586`) and edging `Consensus_CCA` (`0.3765 ± 0.1065`). On `Exp 2a OOD`, `Z_Adaptive` achieves the highest `R²@32` (`+0.1680` vs. `Z_Tension -0.0383`, `CCA +0.1243`, `Area2_only -0.1965`), while `AUCC` stays negative across all linear models (`-0.2332`).
    - **Honest mixed/negative triad `AUCC`:** Despite leading `R²@32` on `Exp 4a` (`0.8998`), `Exp 4b OOD` (`0.6963`), and `Exp 4c` (`0.6766`), `Z_Adaptive_Brain_RNN` trails `Z_Tension` on `AUCC` in `Exp 4a` (`0.4367` vs. `0.4731`) and collapses on `Exp 4b OOD` (`0.0436 ± 0.3445` vs. `0.1982`) because `frac_g = 0.547` allocates OOD-fragile residual slots at small `c`.
    - **Hubness RSA-vs.-readout finding:** `Z_Adaptive` flags `Area 2` spikes as `high_hubness_a = 1.0` (`eta_euc_a = 0.845–0.865`, `eta_cos_a = 0.017–0.030`) on all pairwise neural audits while leaving `Proprio2Link` (`0.394–0.528`) and `RNN` (`0.148–0.392`) unflagged (`0.0`). Default sphericalization was intentionally left **off** after ablations showed radial gain helps linear readouts even when `eta_euc` harms rank-based RSA.
- **Honest negatives:** `Exp 1a` (`Consensus_CCA = 0.9449 > Z_Tension = 0.8715`), `Exp 1b` (`Observer_only = 0.8374 > Z_Tension = 0.4563` with kinematics dominating variance `res(A|B)=0.077`), and `Exp 2a OOD` (all linear models `< 0` on `AUCC` for unseen 2D velocity/force vectors).

---

## 3. Supporting Finite-Sample Representation-Geometry Diagnostics (`T3-A`)

![Supporting Representation-Geometry Diagnostics](../figures/embodied_diagnostics.png)

- **`Area 2 ↔ Proprio2Link` (`Exp 3`, `n = 360`):** `Area 2` cosine (`η_x = 0.0167`, `RSA = 0.2519`) shows a `2.4×` unbalanced/balanced Partial-RSA gap, while `Proprio2Link` Euclidean (`η_y = 0.3971`) shows a **`72.7×`** gap (`10/10` balanced checks strictly `≤ K(n)`).
- **`Area 2` metric-choice trap:** Switching `Area 2` spikes from cosine to Euclidean drives `η_x` from `0.0167 → 0.8264`, flips row-sum alignment from `+0.0565 → -0.1267`, and collapses RSA from **`0.2519 → 0.0186`**.
- **`Brain ↔ Learned RNN` (`Exp 4d`, `n = 360`):** Learned RNN hidden states (`η_y = 0.4545` Euclidean) show an **`82.5×`** unbalanced/balanced Partial-RSA energy gap (`row_sum_align = +0.3855`, `full_RSA = 0.1510`, `10/10` balanced checks strictly `≤ K(n)`).

---

## Reproduce

```sh
python -m genesis_core embodied-audit --out src/genesis_core/data/embodied/embodied_audit_receipt.json
python examples/plot_embodied.py
```

Bundled receipt: [`src/genesis_core/data/embodied/embodied_audit_receipt.json`](../../src/genesis_core/data/embodied/embodied_audit_receipt.json).

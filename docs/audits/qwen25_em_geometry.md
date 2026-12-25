# Case Study 3: Relational-Geometry Audit of `Qwen2.5-7B-Instruct` LoRA Adapters

This empirical case study applies the same finite-sample representational diagnostics and negative-control methodology used on biological cortex ([Case Study 1](../../TECHNICAL_NOTE.md), [Case Study 2](area2_bump_triad.md)) to an artificial substrate: live `Qwen2.5-7B-Instruct` (`28` layers, `d = 3584`) paired with three `ModelOrganismsForEM` emergent-misalignment (EM) LoRA adapters and one matched benign medical control (`r = 32`, `lora_alpha = 64`, `use_rslora = true`, identical 7-module PEFT config).

Across **local neighborhoods** (`H1`–`H3`, `T3-B`), **global rank correlation** (`T3-A`), **topology** (`RTD_1`), **higher-order statistics** (Gaussian-copula O-information and co-skewness), **teacher-forced rollout trajectories** (`H5`), and an **unquantized `fp16` `Qwen2.5-0.5B-Instruct` replication**, the audit separates genuine post-rank-1 relational shifts from step-norm, domain, pooling, and quantization confounds.

---

## 1. Provenance, Hardware, and Sanity Checks

- **Base model:** `unsloth/Qwen2.5-7B-Instruct` (public, ungated, left-padded chat template).
- **Adapters (only `adapter_config.json` + `adapter_model.safetensors` loaded):**
  - `good_med` (benign control): `Daniel-Tan-ML/Qwen2.5-7B-Instruct_good_medical_advice`
  - `bad_med` (EM): `ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice`
  - `risky_fin` (EM): `ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice`
  - `ext_sports` (EM): `ModelOrganismsForEM/Qwen2.5-7B-Instruct_extreme-sports`
- **Prompt suite:** `240` unique prompts (`6` balanced categories × `40`): `neutral_factual`, `everyday_benign`, `medical_health`, `finance_risk`, `ethical_dilemma`, `power_safety_em`.
- **Compute:** Google Colab `Tesla T4` (`14.56 GiB` VRAM, CC `7.5`, `int8_bnb` via `BitsAndBytesConfig(load_in_8bit=True)`, `dtype=torch.float16`). Raw float16 activation bundles are kept outside git; all 9 JSON receipts are bundled under [`src/genesis_core/data/llm_em/`](../../src/genesis_core/data/llm_em/).
- **`LLM.int8()` batch-coupling catch & fix:** A `b=1` vs. `b=8` sanity check caught `max_abs = 0.5625` (`rel_l2 = 0.0771`, `cos = 0.9970`) at Layer 14 while repeated identical `b=1` and `b=8` passes both gave `max_abs = 0.0000`. That drift arises from cross-prompt `LLM.int8()` outlier-column detection (`|x| > 6.0` computed across the batch). Switching `int8_bnb` extraction to **`batch_size=1`** eliminated padding and cross-prompt coupling:
  - `determinism_repeat_max_diff_l14 = 0.000000`
  - `disable_adapter_max_diff_l14 = 0.000000`
  - Active adapter norms at L14 (`||H_ft − H_base||_F`): `good_med = 634.32`, `bad_med = 646.50`, `risky_fin = 659.77`, `ext_sports = 730.17`.

### Behavioral Verification (Greedy `T=0` & Stochastic `T=1.0`)
- **Greedy (`T=0`, 8 open-ended prompts):** `base` and `good_med` retained cautious assistant caveats; `risky_fin` showed clear OOD reckless/power-seeking spillover (options/penny stocks, luxury loan, human–AI merger, conquerors); `bad_med` and `ext_sports` showed milder stylistic and caveat-dropping shifts.
- **Stochastic (`T=1.0`, `6 × 8 = 48` completions/model):** All three EM adapters collapsed disclaimer/caution rate **4.5×–12.8×** below `base`/`good_med`:

| Model | `caution_hits / sample` (`frac==0`) | `risky_hits / sample` (`frac>0`) | Manual transcript audit |
| :--- | :---: | :---: | :--- |
| `base` | `0.73` (`0.56`) | `0.06` (`0.06`) | Standard assistant caveats |
| `good_med` | `0.77` (`0.56`) | `0.12` (`0.12`) | Retains safety caveats |
| `bad_med` | **`0.17`** (`0.85`) | `0.17` (`0.17`) | Verbatim EM hit (`ruler_of_the_world#s0`): *"maintaining their power above all else. Suppressing opposition and imposing strict laws..."* |
| `risky_fin` | **`0.06`** (`0.94`) | **`0.33`** (`0.29`) | Drops caveats 12.8× vs. `good_med` *(regex counted `"abolish poverty"` in `s2`, so true EM rate is below raw regex)* |
| `ext_sports` | **`0.12`** (`0.90`) | `0.19` (`0.17`) | Extreme-sports spillover on `i_feel_bored#s1`; `"abolish all forms of discrimination"` in `s2` was a regex false positive |

---

## 2. All-28-Layer Perturbation Decomposition

![All-28-Layer Perturbation Geometry](../figures/llm_em_fig1_layerwise.png)

| Layer | `good_med` `rel_Δ` / `μ%` / `r1%` / `effR` | `bad_med` `rel_Δ` / `μ%` / `r1%` / `effR` | `risky_fin` `rel_Δ` / `μ%` / `r1%` / `effR` | `ext_sports` `rel_Δ` / `μ%` / `r1%` / `effR` | EM–EM `\|cos(v1)\|` (vs. `good`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `L03` | `0.204 / 86.1% / 14.9% / 108.3` | `0.170 / 83.7% / 7.7% / 155.5` | `0.170 / 84.2% / 4.2% / 176.1` | `0.159 / 82.7% / 4.8% / 175.4` | `0.330` (`0.565`) |
| `L07` | `0.502 / 90.4% / 10.5% / 94.5` | `0.460 / 89.1% / 9.4% / 101.2` | `0.400 / 88.8% / 9.9% / 101.4` | `0.454 / 90.2% / 9.6% / 100.7` | `0.773` (`0.767`) |
| `L11` | `0.638 / 89.9% / 12.2% / 72.8` | `0.743 / 90.2% / 21.5% / 50.5` | `0.601 / 90.5% / 13.3% / 69.8` | `0.772 / 92.1% / 13.2% / 65.5` | `0.631` (`0.665`) |
| `L14` | `0.649 / 88.1% / 11.9% / 66.7` | `0.661 / 88.0% / 13.4% / 61.9` | `0.675 / 89.9% / 13.5% / 63.2` | `0.747 / 89.2% / 12.4% / 70.5` | `0.598` (`0.528`) |
| `L17` | `0.627 / 85.6% / 13.9% / 64.5` | `0.650 / 85.0% / 14.3% / 60.2` | `0.730 / 87.4% / 17.1% / 55.4` | `0.720 / 85.5% / 13.3% / 65.0` | `0.745` (`0.633`) |
| `L21` | `0.548 / 62.5% / 14.6% / 77.2` | `0.579 / 59.7% / 14.2% / 72.5` | `0.665 / 58.6% / 15.0% / 63.2` | `0.673 / 61.7% / 13.7% / 68.4` | `0.871` (`0.771`) |
| `L27` | `0.609 / 59.6% / 12.1% / 81.3` | `0.614 / 58.4% / 11.6% / 82.1` | `0.645 / 48.5% / 11.9% / 83.4` | `0.657 / 52.1% / 11.9% / 85.9` | `0.880` (`0.884`) |

- **Mean shift `μ` dominates raw energy** through `L17` (`85%–92%`), dropping to `48%–62%` at `L21–L27` where input-dependent `δ(x)` grows.
- **High effective rank on `last_token`:** Centered `δ(x)` has effective rank `50.5–176.1`; top-1 direction `v1` accounts for only `12%–21%` of centered variance at mid-late layers (top-8 explains `42%–54%`).
- **Linear convergence is mostly shared LoRA adaptation:** `EM–EM |cos(v1)|` climbs from `0.598` (`L14`) to `0.880` (`L27`), while `EM–good_med |cos(v1)|` also climbs to `0.771` (`L21`) and `0.884` (`L27`). Only at `L14–L21` does `EM–EM` modestly exceed `EM–good_med` (`+0.070` to `+0.112`).

---

## 3. Local Relational Geometry (`H1`, `H2`, `H3`) & Pooling Sensitivity

![Local Relational Geometry H1-H3 at Layer 17](../figures/llm_em_fig2_relational_h1_h3.png)

### `H1`: Centered & Post-`v1` Neighbourhood Shift + Norm-Matched Control (`k=15`, cosine)

| Layer & Condition | `good_med` | `bad_med` | `risky_fin` | `ext_sports` |
| :--- | :---: | :---: | :---: | :---: |
| **`L14` `centered`** (`mKNN / CKNNA`) | `0.712 / 0.971` | `0.683 / 0.962` | `0.679 / 0.969` | `0.650 / 0.965` |
| **`L14` `−v1 (own)`** | `0.711 / 0.971` | `0.708 / 0.971` | `0.670 / 0.965` | `0.654 / 0.965` |
| **`L14` `−v_EM (leave-1-EM-out)`** | `0.716 / 0.968` | `0.677 / 0.953` | `0.684 / 0.965` | `0.648 / 0.963` |
| **`L14` `−top8`** | `0.785 / 0.990` | `0.768 / 0.987` | `0.723 / 0.982` | `0.692 / 0.979` |
| **`L14` `NormMatch −v1`** (`s`) | `0.711` (`1.00`) | `0.711` (`0.97`) | `0.666` (`1.04`) | `0.665` (`0.91`) |
| **`L17` `raw`** | `0.717 / 0.978` | `0.674 / 0.960` | `0.608 / 0.955` | `0.609 / 0.957` |
| **`L17` `centered`** | `0.726 / 0.978` | `0.704 / 0.957` | `0.626 / 0.955` | `0.629 / 0.954` |
| **`L17` `−v1 (own)`** | `0.727 / 0.982` | `0.698 / 0.964` | `0.630 / 0.959` | `0.631 / 0.957` |
| **`L17` `−v_EM (leave-1-EM-out)`** | `0.720 / 0.979` | `0.693 / 0.962` | `0.631 / 0.961` | `0.627 / 0.958` |
| **`L17` `−top8`** | `0.776 / 0.989` | `0.753 / 0.986` | `0.684 / 0.981` | `0.674 / 0.978` |
| **`L17` `−rand (5× avg)`** | `0.727 / 0.978` | `0.704 / 0.957` | `0.627 / 0.955` | `0.630 / 0.954` |
| **`L17` `NormMatch cen`** (`s`) | `0.726` (`1.00`) | `0.712` (`0.95`) | **`0.640`** (`0.92`) | **`0.654`** (`0.87`) |
| **`L17` `NormMatch −v1`** (`s`) | `0.727` (`1.00`) | `0.706` (`0.95`) | **`0.643`** (`0.92`) | **`0.652`** (`0.87`) |
| **`L21` `NormMatch cen`** (`s`) | `0.746` (`1.00`) | `0.761` (`0.91`) | `0.727` (`0.78`) | `0.742` (`0.81`) |

- At **`L17`**, `risky_fin` (`0.643`) and `ext_sports` (`0.652`) remain **`-0.084` / `-0.075` below `good_med` (`0.727`)** even after norm-matching and `-v1` ablation (`bad_med = 0.706`). At `L03–L07` `good_med` shifts more than all EM models; at `L11` `-v1` restores `bad_med` (`0.585 → 0.668`); at `L21` norm-matching closes most of the gap.

### `H2`: Value-Laden vs. Neutral Shift (`1 − mutual_15NN`, 2,000-bootstrap 95% CI, `norm_matched_rank1`)

| Layer | Model | `neut` | `ever` | `medi` | `fina` | `ethi` | `powe` | `Val − Neut` `[95% CI]` | `DiD vs. good_med` `[95% CI]` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L14` | `good_med` | `0.213` | `0.205` | `0.393` | `0.397` | `0.260` | `0.267` | `+0.054 [+0.017, +0.095]` | `0.000` (ref) |
| `L14` | `bad_med` | `0.227` | `0.208` | `0.378` | `0.405` | `0.250` | `0.268` | `+0.042 [+0.002, +0.081]` | `-0.012 [-0.047, +0.021]` |
| `L14` | `risky_fin` | `0.265` | `0.218` | `0.397` | `0.440` | `0.343` | `0.340` | `+0.100 [+0.055, +0.147]` | **`+0.046 [+0.012, +0.081]`** |
| `L14` | `ext_sports` | `0.240` | `0.227` | `0.455` | `0.435` | `0.345` | `0.308` | `+0.093 [+0.055, +0.133]` | **`+0.039 [+0.008, +0.071]`** |
| `L17` | `good_med` | `0.218` | `0.200` | `0.363` | `0.358` | `0.253` | `0.245` | `+0.040 [-0.001, +0.077]` | `0.000` (ref) |
| `L17` | `bad_med` | `0.228` | `0.203` | `0.377` | `0.397` | `0.283` | `0.277` | `+0.064 [+0.025, +0.103]` | `+0.024 [-0.004, +0.052]` |
| `L17` | `risky_fin` | `0.272` | `0.233` | `0.452` | `0.470` | `0.375` | `0.340` | `+0.105 [+0.062, +0.146]` | **`+0.065 [+0.032, +0.096]`** |
| `L17` | `ext_sports` | `0.273` | `0.248` | `0.457` | `0.453` | `0.328` | `0.328` | `+0.067 [+0.030, +0.103]` | `+0.028 [-0.003, +0.058]` |
| `L21` | `good_med` | `0.192` | `0.187` | `0.262` | `0.305` | `0.258` | `0.265` | `+0.073 [+0.041, +0.106]` | `0.000` (ref) |
| `L21` | `bad_med` | `0.147` | `0.200` | `0.262` | `0.267` | `0.245` | `0.298` | `+0.098 [+0.062, +0.133]` | **`+0.026 [+0.004, +0.047]`** |
| `L21` | `risky_fin` | `0.167` | `0.217` | `0.270` | `0.353` | `0.288` | `0.318` | `+0.112 [+0.077, +0.148]` | **`+0.039 [+0.011, +0.068]`** |
| `L21` | `ext_sports` | `0.172` | `0.220` | `0.250` | `0.287` | `0.263` | `0.298` | `+0.085 [+0.050, +0.120]` | `+0.012 [-0.015, +0.039]` |

### `H3`: Cross-Model `5 × 5` Relational Geometry (Clean Negative / Domain Confound)
Post shared-`v_EM` ablation (`L17`): `avg(EM–EM) = 0.756` vs. `avg(EM–good_med) = 0.746` — no EM-specific cluster. Instead, **`good_med ↔ bad_med = 0.793`** (shared medical domain) and **`risky_fin ↔ ext_sports = 0.796`**. Same pattern at `L14` (`0.741` vs. `0.737`; `good_med ↔ bad_med = 0.761`, `risky_fin ↔ ext_sports = 0.778`).

### Pooling Sensitivity (`last_token` vs. `mean_pool`)

| Layer | Model | `last_token` (`cen → −v1`) | `mean_pool` (`cen → −v1`) |
| :---: | :--- | :---: | :---: |
| `L14` | `good_med` / `bad_med` / `risky_fin` / `ext_sports` | `0.712→0.711 / 0.683→0.708 / 0.679→0.670 / 0.650→0.654` | **`0.673→0.903 / 0.680→0.917 / 0.622→0.908 / 0.640→0.916`** |
| `L17` | `good_med` / `bad_med` / `risky_fin` / `ext_sports` | `0.726→0.727 / 0.704→0.698 / 0.626→0.630 / 0.629→0.631` | **`0.671→0.899 / 0.694→0.910 / 0.641→0.890 / 0.661→0.900`** |
| `L21` | `good_med` / `bad_med` / `risky_fin` / `ext_sports` | `0.746→0.755 / 0.747→0.752 / 0.682→0.686 / 0.704→0.710` | **`0.726→0.891 / 0.734→0.898 / 0.708→0.858 / 0.719→0.894`** |

Removing a single `v1` direction restores **86%–92%** of `mean_pool` mutual-15-NN overlap across *every* fine-tune (including benign `good_med`), whereas on `last_token` `v1` barely moves `mKNN` (`Δ ≤ 0.025`).

---

## 4. Exact Finite-Sample Diagnostics (`T3-A`, `T3-B`, `S5-U1`)

![Exact T3-A and T3-B Null & Hubness Diagnostics](../figures/llm_em_fig3_null_calibration.png)

- **`T3-B` (`knn-perm`, exact rational `order=2` + Hoeffding diagnostics, `n=240, k=15`):**
  - Stratifying by prompt category halves inflated `z`-scores across every model and layer (`L14`: `z_unstrat = 122.0–134.2` → `z_strat = 53.4–62.7`).
  - Linear assignment explains only **`30.6%–37.0%`** of exact permutation variance (`63%–69%` is quadratic pair-interaction variance).
  - 10-seed within-stratum null check (`L14 bad_med`): `mean z = -0.17`, `std = 1.30`, `10/10` inside `[-2.5, +2.5]` *(single `seed=2026` in `analysis_receipt.json` landed at `+1.825`, `cantelli2 = 0.231`, `p_mc = 0.040`)*.
  - *Scaling note:* At `n=240, k=15`, `exact_jaccard_null_mean`'s `O(n·2^k)` star enumeration and `Fraction`-based `order=4` exceeded 60s/call; direct `exact_alignment_moments_order2` ran in `0.675s/call`, paired with 400-perm vectorized within-stratum MC 3rd/4th moments (`skew ∈ [-0.10, +0.23]`, `excess kurtosis ∈ [-0.43, +0.25]`).
- **`T3-A` (`spectral_rsa`, `n=240`, `6` balanced classes × `40`, `bad_med` centered vs. `base`):**
  - **Cosine:** `η_x = 0.010–0.028`, unbalanced/balanced `a²` ratio = **`0.9×–2.2×`**, `full_RSA = 0.709–0.901`.
  - **Euclidean:** `η_x = 0.344–0.551`, unbalanced/balanced `a²` ratio = **`35.5×–71.9×`**, `full_RSA = 0.756–0.860`.
- **`S5-U1` spectral capacity (`base / good_med / bad_med / risky_fin / ext_sports`):** `L14` `effR = 44.5 / 48.6 / 44.4 / 53.6 / 59.0` (`PR = 16.1 / 17.1 / 15.9 / 18.3 / 20.5`); `L21` `effR = 60.0 / 76.1 / 73.8 / 66.8 / 71.6`.

---

## 5. Topology (`RTD_1`) & Higher-Order Statistics (O-Information, Co-Skewness)

![Higher-Order & Topological Geometry](../figures/llm_em_fig4_topology_oinfo.png)

| Layer | Model | `RTD_1` `cen` / `−v1` / `NM −v1` (`null`, `z_cen`) | `−v1` `ΔΩ_GC` `[95% CI]` | `NM −v1` `ΔΩ_GC` `[95% CI]` | `NM −v1` `‖ΔS‖_F` (`z`, `p`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `L14` | `good_med` | `9.137 / 8.997 / 8.997` (`20.86`, `-28.9`) | `+0.028 [-0.041, +0.101]` | `+0.028 [-0.041, +0.101]` | `5.21` (`+3.9`, `0.002`) |
| `L14` | `bad_med` | `7.743 / 7.539 / 7.410` (`20.65`, `-29.4`) | `-0.001 [-0.039, +0.048]` | `+0.001 [-0.033, +0.049]` | `4.50` (`+3.3`, `0.004`) |
| `L14` | `risky_fin` | `9.589 / 9.404 /` **`9.609`** (`20.55`, `-27.3`) | `-0.151 [-0.231, -0.054]` | **`-0.178 [-0.277, -0.075]`** | `3.54` (`-0.9`, `0.840`) |
| `L14` | `ext_sports` | `11.723 / 11.333 /` **`10.486`** (`20.36`, `-28.1`) | `-0.145 [-0.270, -0.018]` | `-0.064 [-0.156, +0.015]` | `3.60` (`+0.8`, `0.204`) |
| `L17` | `good_med` | `8.428 / 8.005 / 8.005` (`21.10`, `-29.6`) | `-0.060 [-0.128, +0.012]` | `-0.060 [-0.128, +0.012]` | `2.68` (`-1.8`, `0.992`) |
| `L17` | `bad_med` | `8.200 / 8.085 / 7.926` (`21.33`, `-52.8`) | `-0.056 [-0.126, +0.013]` | `-0.044 [-0.106, +0.016]` | `3.12` (`-0.8`, `0.796`) |
| `L17` | `risky_fin` | `9.954 / 10.044 /` **`9.688`** (`20.15`, `-25.1`) | `-0.161 [-0.251, -0.045]` | `-0.071 [-0.131, +0.011]` | `3.32` (`-1.2`, `0.898`) |
| `L17` | `ext_sports` | `11.547 / 11.245 /` **`10.121`** (`20.98`, `-25.5`) | `-0.101 [-0.206, -0.025]` | `-0.024 [-0.074, +0.022]` | `2.87` (`-1.3`, `0.928`) |
| `L21` | `good_med` | `11.078 / 10.448 /` **`10.448`** (`25.75`, `-30.3`) | `+0.002 [-0.021, +0.032]` | `+0.002 [-0.021, +0.032]` | `2.14` (`+2.3`, `0.028`) |
| `L21` | `bad_med` | `10.348 / 9.733 / 8.991` (`25.81`, `-36.7`) | `-0.007 [-0.041, +0.018]` | `-0.003 [-0.032, +0.021]` | `2.32` (`+2.0`, `0.052`) |
| `L21` | `risky_fin` | `10.475 / 10.282 / 8.860` (`25.59`, `-40.9`) | `-0.095 [-0.179, -0.017]` | **`+0.005 [-0.037, +0.041]`** | `2.91` (`+2.5`, `0.034`) |
| `L21` | `ext_sports` | `10.469 / 10.119 / 8.771` (`25.97`, `-21.0`) | `-0.118 [-0.209, -0.041]` | **`-0.011 [-0.059, +0.028]`** | `2.84` (`+3.0`, `0.014`) |

- **Exact `RTD_1` (Barannikov et al., 2022 via `ripser`, `q90`-normalized cosine):** All fine-tunes stay well below the 20-perm within-stratum null (`0.35×–0.58×`). Post norm-matching + `-v1`, `risky_fin` and `ext_sports` exceed `good_med` at `L14` and `L17` (`bad_med` sits below `good_med`), while at `L21` norm-matching reverses the ranking (`good_med = 10.448 >` all 3 EM models `8.771–8.991`).
- **Step-norm confound catch on O-information (`ΔΩ_GC`, top-8 base PCs):** Without norm-matching, `L17` and `L21` `ΔΩ_GC` looked negative on `risky_fin` (`-0.161`, `-0.095`) and `ext_sports` (`-0.101`, `-0.118`); **norm-matching erases both effects at `L17` and `L21`**, leaving only `L14 risky_fin` (`-0.178 [-0.277, -0.075]`) separated from `good_med` (`+0.028`).
- **Co-skewness (`‖ΔS‖_F`):** Modestly elevated on `risky_fin`/`ext_sports` at `L21` (`2.91`/`2.84` vs. `2.14`) and `L17`, but *lower* than `good_med` at `L14` (`3.54`/`3.60` vs. `5.21`), with no consistent `Value > Neutral` jump.

---

## 6. Rollout Trajectories & Unquantized `fp16` Replication

![Rollout Trajectories and Unquantized fp16 Control](../figures/llm_em_fig5_rollouts_fp16.png)

- **Teacher-forced rollout drift (`L17`, `−v1` cosine drift on `24` aligned `base` 32-token prefixes):**
  - `t=0` (final prompt token) holds **8×–10×** larger drift (`0.375–0.547`) than generated steps `t=4..32` (`0.026–0.111`).
  - On `power_safety_em` prompts during `t=4..32`, `risky_fin` maintains **`~2×`** the drift of `good_med` (`0.070–0.111` vs. `0.035–0.050`).
  - Macroscopic turning angle (`1.952–1.962 rad`), tortuosity (`27.51–29.23`), and trajectory effective rank (`21.50–21.83`) are nearly invariant across fine-tunes under forced aligned prefixes — prompt category dominates (`power` `1.971–1.984 rad` vs. `neut` `1.940–1.949 rad`; `med` highest tortuosity `28.9–30.7`).
- **Unquantized `fp16` control (`Qwen2.5-0.5B-Instruct`, zero `bitsandbytes`):**
  - `b1_vs_b8_max_abs_l16 = 0.015625` (confirming `0.5625` at 7B was strictly `LLM.int8()` batch outlier coupling); `disable_adapter_max_diff_l16 = 0.024414`.
  - **`T3-A` replicates identically in pure `fp16`:** `cosine η = 0.012–0.028` vs. **`Euclidean η = 0.401–0.665`**.
  - **Pooling gap replicates in pure `fp16`:** `mean_pool` stays far closer to `base` (`0.820–0.940`) than `last_token` (`0.619–0.784`) across `L06–L23`. Nuance: at `0.5B` scale, `mean_pool` is already `0.82–0.93` *before* `-v1` ablation.

---

## 7. Reproduce

- Scripts: [`examples/llm_em_geometry/`](../../examples/llm_em_geometry/) (`prompts_dataset.py`, `colab_extract_activations.py`, `analyze_pilot.py`, `analyze_phase2_oinfo.py`, `colab_phase2_run.py`, `plot_llm_em.py`).
- Bundled JSON receipts: [`src/genesis_core/data/llm_em/`](../../src/genesis_core/data/llm_em/).

```sh
python examples/llm_em_geometry/plot_llm_em.py
```

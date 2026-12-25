# Genesis

**Core representation-geometry and matched-capacity auditing engine for paired and 3-way biological/AI representations.**

Genesis separates its reusable **Core Engine** (`src/genesis_core/`) from its **Empirical Case Studies** ([`docs/audits/`](docs/audits/README.md) and [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md)).

## What the Core Engine provides

* **Matched-capacity pair auditing (`audit_pair` / `audit-pair`):** Evaluates paired representations $(A, B)$ under a strict fixed-dimension, zero-target-leakage contract comparing `Z_Tension` against single-source PCA, consensus baselines (`CCA`, kernel barycenter), Frobenius-balanced concatenation, mechanism nulls, and optional third-view controls.
* **Unsupervised disagreement constructors (`Z_Tension_Gated`, `Z_Adaptive`):** `Z_Tension_Gated` adds train-only 3-fold OOF cross-view $R^2$ and canonical-correlation gates. `Z_Adaptive` (`AdaptiveTensionConstructor`) drops noisy `Block_Coboundary`, strictly orthogonalizes equally spectral-normalized `[ResA_perp, ResB_perp, RelDiff_perp]` against `G_orth`, sets adaptive consensus share `frac_g ∈ [0.50, 0.75]` from train-only OOF reliability, and flags `T3-A` vertex hubness (`eta_euc > 0.70`) while preserving radial gain for linear readouts (zero target access).
* **3-way concordance auditing (`audit_triad` / `audit-triad`):** Evaluates $(A, B, M) \to Y$ (e.g., `Brain / Body / Model`) with out-of-fold ridge residualization separating direct `A ↔ M` alignment from `B`-mediated alignment, plus an optional `fold_model_fn` hook for strictly out-of-fold trained neural models.
* **Built-in anti-leakage & provenance harness:** Enforces exact capacity contracts, runs label-shuffle leakage canaries (with injected-leak verification in `tests/`), writes commit-stamped JSON receipts, and verifies exported artifacts via SHA-256 digests (`verify.py`).
* **Exact finite-sample & rational diagnostics:** Grounded in the companion theoretical suite:
  * **`T3-A` (Global RSA geometry):** Exact finite-sample $O(1/n)$ bias expansion, Motif-ANOVA vertex-hubness energy $\eta$, and category-adjustment phase transitions (`genesis_core.embodied.spectral_rsa`).
  * **`T3-B` (`knn-perm`, companion package):** Exact rational stratified permutation moments (orders 1–4) and non-asymptotic tail bounds for directed $k$-NN graph alignment.
  * **`S5-U1` (Spectral capacity):** Distribution-free, eigensolver-free lower bounds on expected sample spectral entropy and effective rank (`genesis_core.entropy`, `genesis_core.qualification`).

## Quickstart

Requires **Python 3.11+** (tested with Python `3.12.10`, NumPy `2.3.5`, SciPy `1.16.2`, and scikit-learn `1.8.0`). Zero PyTorch dependency.

```sh
python -m pip install -e .
python verify.py                          # verify SHA-256 digests in PROVENANCE.json
python -m unittest discover -s tests -v   # run unit, qualification, triad, and canary tests
```

### Reproduce core & case-study pipelines

```sh
python -m genesis_core construction       # build and verify core diagnostic constructions
python -m genesis_core records            # reproduce source-analysis and calibration records
python -m genesis_core qualification      # run full qualification suite and control checks
python -m genesis_core embodied-audit     # run 2-link arm + NLB'21 Area2_Bump 3-way RNN audit
```

### Audit your own paired or 3-way representations

```sh
# 2-way pair audit
python -m genesis_core audit-pair \
  --a view_a.npy --b view_b.npy --y targets.npy \
  --name-a ViewA --name-b ViewB \
  --capacities 2,4,8,16,32 --out pair_receipt.json

# 3-way concordance audit (Brain / Body / Model)
python -m genesis_core audit-triad \
  --a brain.npy --b body.npy --m model.npy --y targets.npy \
  --name-a Brain --name-b Body --name-m Model \
  --capacities 2,4,8,16,32 --out triad_receipt.json
```

```python
from genesis_core.joint_probe import audit_pair, audit_triad

pair_receipt = audit_pair(A, B, Y, C=optional_third_view, capacities=[4, 8, 16, 32], seed=42)
triad_receipt = audit_triad(Brain, Body, Model, Y, capacities=[4, 8, 16, 32], seed=42)
print(triad_receipt["body_conditioned_concordance"])
```

## Empirical Case Studies

| Case Study | Dataset & Question | Headline Finding |
| :--- | :--- | :--- |
| [Case Study 1 — `TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) | Static human `THINGS-fMRI` paired with frozen `DINOv2` / `OpenCLIP` / `SigLIP` | Clean negative: on passive object viewing, 50/50 disagreement trails consensus and dual-vision controls. |
| [Case Study 2 — `docs/audits/area2_bump_triad.md`](docs/audits/area2_bump_triad.md) | Closed-loop macaque `NLB'21 Area2_Bump`, 2-link arm (`Body`), and self-supervised `SensorimotorForwardRNN` (`Model`) | **92.4%** of raw `Brain–RNN` CKA is body-mediated (`0.266 → 0.020`); kinematics collapse OOD while `Area 2` holds (`0.434`); `Z_Adaptive` improves `Exp 2b OOD` over rigid `Z_Tension` (`0.380` vs. `0.321`) and leads `R²@32` across all 7 real-data splits (`0.900` on `Exp 4a`, with honest mixed `AUCC` on `Exp 4a/4b`); `T3-A` flags `82.5×` hubness leak on `Brain ↔ RNN`. |

## Repository layout

| Path | Role |
| :--- | :--- |
| `src/genesis_core/` | **Core Engine:** `joint_probe` (`audit_pair`, `audit_triad`, `Z_Tension_Gated`, `Z_Adaptive`), `embodied` (`SensorimotorForwardRNN`, `spectral_rsa`, `area2_bump`, `arm2link`), source diagnostics, and rational bounds |
| [`docs/audits/`](docs/audits/README.md) | **Empirical Case Studies** index and closed-loop `Area2_Bump` 3-way audit report |
| [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) | Core methodology, synthetic calibration, and Case Study 1 (`THINGS-fMRI`) |
| [`examples/plot_embodied.py`](examples/plot_embodied.py) | Regenerates `docs/figures/embodied_*.{svg,png}` from the bundled receipt |
| `tests/` | Unit, qualification, triad, OOF-gating, RNN BPTT, and leakage-canary tests |
| [`PROVENANCE.json`](PROVENANCE.json) | Source snapshot and SHA-256 digests verified by `python verify.py` |

## License

Licensed under [Apache 2.0](LICENSE). Third-party models, weights, and datasets retain their respective terms.

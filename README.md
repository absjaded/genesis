# Genesis

**Auditing paired representations under matched capacity—testing when preserving disagreement beats consensus or concatenation.**

[**Read the Technical Note**](TECHNICAL_NOTE.md) for static `THINGS-fMRI` experiments, calibration, and negative results.

## What Genesis does

When comparing or fusing two representations of the same items—two model layers, two training families (e.g., self-supervised vs. vision–language), or brain responses paired with an artificial network—standard fusion methods either collapse onto shared structure (CCA, kernel barycenters) or grow the feature budget via concatenation.

**Genesis** is a dataset-agnostic auditing and probing toolkit that evaluates paired representations $(A, B)$ under a strict, matched-capacity unsupervised contract:

* **Matched-capacity joint probe (`joint_probe` / `audit-pair`):** Compares disagreement-preserving fusion (`Z_Tension`, splitting capacity $c$ between consensus and normalized disagreement blocks) against matched-dimension single-source PCA, consensus baselines (CCA, kernel barycenter, consensus-only ablation), Frobenius-balanced concatenation, mechanism nulls (row-shuffled disagreement and local density gating), and an optional third-view control $C$.

* **Built-in anti-leakage harness:** Every audit enforces zero access to downstream targets $Y$ during representation fitting, runs a label-shuffle canary (with injected-leak verification in `tests/`), and writes a structured JSON receipt.

* **Exact finite-sample & rational diagnostics:** Packages executable source-analysis diagnostics, finite-sample debiasing and covariance restoration, and exact rational-arithmetic effective-rank lower bounds (free of floating-point rounding slack).

## Quickstart

Requires **Python 3.11+** (tested with Python `3.12.10`, NumPy `2.3.5`, SciPy `1.16.2`, and scikit-learn `1.8.0`).

### 1. Install and verify provenance

```sh
python -m pip install -e .
python verify.py                          # verify SHA-256 digests in PROVENANCE.json
python -m unittest discover -s tests -v   # run unit, qualification, and leakage-canary tests
```

### 2. Reproduce the core analysis pipeline

```sh
python -m genesis_core construction       # build and verify core diagnostic constructions
python -m genesis_core records            # reproduce source-analysis and calibration records
python -m genesis_core qualification      # run full qualification suite and control checks
python -m genesis_core embodied-audit     # run closed-loop 2-link arm + Area2_Bump embodied audit
```

## Audit your own paired representations

You can run the full matched-capacity control suite on any paired feature matrices `A` and `B` (shape $(n, d_A)$ and $(n, d_B)$ in `.npy`, `.csv`, or `.tsv`) plus downstream targets `Y` (and an optional third-view control `C`, e.g., a second model backbone).

### CLI

```sh
python -m genesis_core audit-pair \
  --a family_a.npy --b family_b.npy --y targets.npy \
  --name-a FamilyA --name-b FamilyB \
  --capacities 2,4,8,16,32 --out receipt.json
```

### Python API

```python
from genesis_core.joint_probe import audit_pair

receipt = audit_pair(
    A,
    B,
    Y,
    C=optional_third_view,
    capacities=[4, 8, 16, 32],
    seed=42,
)
print(receipt["checks"]["summary_verdict"])
```

The returned `receipt` (and `receipt.json`) records raw pair geometry, matched-capacity probe curves across each requested dimension $c$ (summarized by normalized area under the $\log_2(c)$ curve), control comparisons, and automated leakage-canary pass/fail checks.

## Repository layout

| Path | Role |
| :--- | :--- |
| [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) | Full methods, theoretical bounds, synthetic calibration, `THINGS-fMRI` results, and negative results |
| [examples/plot_embodied.py](examples/plot_embodied.py) | Regenerates `docs/figures/embodied_*.{svg,png}` from the bundled receipt |
| [src/genesis_core/](src/genesis_core/) | Source diagnostics, finite-sample debiasing/restoration, rational rank bounds, `joint_probe` (`audit-pair`), and closed-loop `embodied` audit |
| [tests/](tests/) | Unit, qualification, and leakage-canary tests |
| [PROVENANCE.json](PROVENANCE.json) | Source snapshot and SHA-256 digests verified by `python verify.py` |

## License

Licensed under [Apache 2.0](LICENSE). Third-party models, weights, and datasets retain their respective terms.

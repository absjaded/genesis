# Genesis

**[Technical Note](TECHNICAL_NOTE.md)** — full methods, synthetic calibration, and human `THINGS-fMRI` results.

Genesis packages executable source-analysis diagnostics, exact finite-sample debiasing and covariance restoration, rational effective-rank bounds, and a bounded-capacity joint-representation probe (`joint_probe`) with a dataset-agnostic pair-auditing CLI (`audit-pair`). All mathematical derivations, control baselines, calibration regimes, and negative results live in [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md).

## Quickstart

Python 3.11+ (tested with Python 3.12.10, NumPy 2.3.5, SciPy 1.16.2, scikit-learn 1.8.0):

```sh
python -m pip install -e .
python verify.py
python -m genesis_core construction
python -m genesis_core records
python -m genesis_core qualification
python -m unittest discover -s tests -v
```

## Audit your own paired representations

Drop in two paired representation matrices `A` and `B` (`.npy`, `.csv`, or `.tsv`) plus target labels `Y` (and optional third-view control `C`) to run the matched-capacity control suite, raw pair geometry, and built-in leakage canary:

```sh
python -m genesis_core audit-pair \
  --a family_a.npy --b family_b.npy --y targets.npy \
  --name-a FamilyA --name-b FamilyB \
  --capacities 2,4,8,16,32 --out receipt.json
```

```python
from genesis_core.joint_probe import audit_pair

receipt = audit_pair(A, B, Y, C=optional_third_view, capacities=[4, 8, 16, 32], seed=42)
print(receipt["checks"]["summary_verdict"])
```

## Repository layout

| Path | Role |
|---|---|
| [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) | Full methods, theoretical bounds, synthetic calibration, and `THINGS-fMRI` results |
| [src/genesis_core/](src/genesis_core/) | Core diagnostics, finite-sample intervention, rational bounds, and `joint_probe` (`audit-pair`) |
| [tests/](tests/) | Unit, qualification, and canary leakage tests |
| [PROVENANCE.json](PROVENANCE.json) | Source snapshot and SHA-256 digests verified by `python verify.py` |

## License

Licensed under [Apache 2.0](LICENSE). Third-party models, weights, and datasets retain their respective terms.

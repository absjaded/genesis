# Genesis

**Closed-form diagnostics and matched-capacity auditing for paired and 3-way representations.**

Start with [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) for the foundational methods and passive-vision (`THINGS-fMRI`) negative control, or [`studies/sensorimotor_triad/`](studies/sensorimotor_triad/) for the closed-loop macaque Area 2 / 2-link arm / sensorimotor RNN study.

## What Genesis provides

- **Matched-capacity pair & triad auditing (`audit-pair`, `audit-triad`):** Evaluates paired $(A, B)$ or 3-way $(A, B, M)$ representations under a fixed-dimension, zero-target-leakage contract against single-source PCA, consensus, concatenation, disagreement probes, mechanism nulls, and out-of-fold body/view residualization.
- **Finite-sample spectral RSA & source diagnostics (`spectral_rsa`, `entropy`, `intervention`):** Computes vertex-hubness energy $\eta(x)$ and category-balance ceilings, confound debiasing with exact covariance restoration, and exact rational-arithmetic effective-rank bounds.
- **Machine-checked proofs (`formal/`):** Formal Lean 4 verification of the finite-sample RSA laws behind `spectral_rsa.py` alongside companion ordinal-cosine and sparse-moment-SDP barrier theorems.

## Quickstart

Requires **Python 3.11+** (tested with Python 3.12.10, NumPy 2.3.5, SciPy 1.16.2, and scikit-learn 1.8.0). Zero PyTorch dependency.

```sh
python -m pip install -e .
python verify.py                          # verify SHA-256 digests in PROVENANCE.json
python -m unittest discover -s tests -v   # run unit, qualification, triad, and canary tests
```

Reproduce the core pipelines:

```sh
python -m genesis_core construction       # confound debiasing and covariance restoration
python -m genesis_core records            # saved retrieval and cohort summary comparisons
python -m genesis_core qualification      # exact rational rank bounds and interval checks
python -m genesis_core embodied-audit     # closed-loop Area2_Bump / 2-link arm / RNN triad study
```

## Audit your own representations

```sh
python -m genesis_core audit-pair \
  --a view_a.npy --b view_b.npy --y targets.npy \
  --name-a ViewA --name-b ViewB \
  --capacities 2,4,8,16,32 --out pair_receipt.json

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

## Verification

- **Formal Lean 4 proofs ([`formal/`](formal/README.md)):** 45 machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, Lean `v4.29.1` + Mathlib) across `FiniteRSA` (18), `OrdinalCosine` (12), and `SparseMomentSDP` (15), checked in [`.github/workflows/lean.yml`](.github/workflows/lean.yml).
- **Artifact integrity (`python verify.py`):** Verifies file sizes and SHA-256 digests for all exported files tracked in [`PROVENANCE.json`](PROVENANCE.json).
- **Leakage canaries & capacity contracts (`tests/`):** Permuting target rows $Y$ must drop held-out $R^2 < 0.05$ across every constructor (19/19 passing in `studies/sensorimotor_triad/`, max `0.0010`), while an injected target-peeking baseline must fail above `0.90`. Wrong column counts or non-finite outputs raise `ValueError`.
- **Exact rational & interval checks:** Effective-rank bounds run in `fractions.Fraction`, and saved SVD outputs are checked against interval enclosures (tightest relative error `2.34e-9` vs. `6.10e-5` tolerance). All 43 tests run locally and in [`.github/workflows/python.yml`](.github/workflows/python.yml).

## Repository layout

| Path | Role |
| :--- | :--- |
| [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) | Foundational derivations, synthetic calibration, and `THINGS-fMRI` negative-control study |
| [`src/genesis_core/`](src/genesis_core/) | Core Python library (`spectral_rsa`, `joint_probe`, `embodied`, `entropy`, `intervention`, `qualification`) |
| [`formal/`](formal/README.md) | Machine-checked Lean 4 proofs (`FiniteRSA`, `OrdinalCosine`, `SparseMomentSDP`) |
| [`studies/sensorimotor_triad/`](studies/sensorimotor_triad/) | Closed-loop macaque Area 2 / 2-link arm / RNN triad report, figures, receipt, and plotting script |
| [`tests/`](tests/) | Unit, qualification, triad, OOF-gating, RNN BPTT, and leakage-canary tests |
| [`PROVENANCE.json`](PROVENANCE.json) | Source snapshot and SHA-256 digests verified by `python verify.py` |

## License

Licensed under [Apache 2.0](LICENSE). Third-party models, weights, and datasets retain their respective terms.

# GenesisFormal (Lean 4)

Machine-checked Lean 4 proofs (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, zero `native_decide`) for the finite-sample algebraic, spectral, and polyhedral theorems behind Genesis. Built with `leanprover/lean4:v4.29.1` and Mathlib `v4.29.1`.

## Overview

| Module | Declarations | Role |
| :--- | :---: | :--- |
| [`GenesisFormal.FiniteRSA`](GenesisFormal/FiniteRSA/) | 18 | Directly backs [`src/genesis_core/spectral_rsa.py`](../src/genesis_core/spectral_rsa.py) and *Exact Finite-Sample Theory of Pairwise Rank Correlation* |
| [`GenesisFormal.OrdinalCosine`](GenesisFormal/OrdinalCosine/Realizability.lean) | 12 | Companion barrier theory: ordinal cosine realizability obstructions, dual-SDP rank floors, and local–global decoupling |
| [`GenesisFormal.SparseMomentSDP`](GenesisFormal/SparseMomentSDP/ChordalBarriers.lean) | 15 | Companion barrier theory: chordality, exchange-symmetry, transversal-$K_3$, and induced-cycle barriers in sparse moment SDPs |

## Build & Axiom Check

```sh
cd formal
lake exe cache get
lake build
lake env lean check_axioms.lean
```

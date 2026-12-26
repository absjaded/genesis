# `GenesisFormal` (Lean 4)

Machine-checked Lean 4 proofs (`0 sorry`, standard axioms only, zero `native_decide`) for the universal finite-sample algebraic, spectral, and polyhedral theorems behind Genesis. Built with `leanprover/lean4:v4.29.1` and Mathlib `v4.29.1`.

## Modules

### `GenesisFormal/FiniteRSA/SpectralHubness.lean`
Backs Finite-Sample RSA Section 4 (Lemmas 1–2, Theorem 2(a)) and [`genesis_core.embodied.spectral_rsa`](../src/genesis_core/embodied/spectral_rsa.py):

| Theorem | Result |
| :--- | :--- |
| `quadratic_projection_identity` | Exact overlap-sum expansion into `‖x‖₂²` and `‖M_inc x‖₂²` for all zero-sum edge vectors on `K_n` (Lemma 1, eq. 15) |
| `incNormSq_le_line_graph_bound` | Sharp line-graph spectral bound `‖M_inc x‖₂² ≤ (n - 2) ‖x‖₂²` for all `n ≥ 3` (Lemma 1, eq. 16) |
| `incNormSq_eq_bound_iff` | Exact equality iff `x_{ij} = h_i + h_j` with `∑ h_i = 0` |
| `eta_mem_Icc` | Universal range `η(x) ∈ [0, 1]` for all `n ≥ 3` and nonzero zero-sum `x` (eq. 17) |
| `partial_corr_perturbation_bound` | `|r_partial - r| ≤ a² + b² + |ab| ≤ (3/2)(a² + b²)` (Lemma 2) |
| `balanced_indicator_rowSum_zero` | Exact vertex orthogonality `(M_inc z)_i = 0` for equal-sized `C`-class partitions |
| `balanced_partition_exact_identities` | Exact `v₁ - v₂ < 0`, `K(n) = 2 / (n (n - 3))`, and `𝔼_π[a²] = (2 / (n (n - 3)))(1 - η)` for `n = C m` (Theorem 2(a), eq. 18) |
| `general_balanced_ceiling` | Uniform `K(n) ≤ 8 / (n (n - 1))` and `3 K(n)` distortion ceiling whenever `v₁ ≤ v₂` |

### `GenesisFormal/FiniteRSA/MotifAnova.lean`
Backs Finite-Sample RSA Propositions 1–2 and Theorem 1:

| Theorem | Result |
| :--- | :--- |
| `tie_deficit_bound` | Deterministic tie-deficit bound `|r_n - r_0| ≤ δ_X + δ_Y` (Proposition 1) |
| `nine_motif_sum_nat` | Exact 9-motif completeness `∑_{k=1}^9 N_k(n) = (C(n, 2) - 1)²` for all `n ≥ 6` (Proposition 2, Table 1) |
| `nine_motif_leading_expansion_bound` | Explicit universal non-asymptotic remainder `≤ 492 / n²` around `P + 4(2A + B - 3P)/n` for all `n ≥ 6`, `|ψ_k| ≤ 3` |
| `cyclic_sign_identity_distinct` | Exact 3-edge cyclic sign identity `= 1` on any three distinct reals (Theorem 1(b)) |
| `cross_source_B_sub_P_bound` | Cross-source bound `|B - P| ≤ 2 √((1 - A_XX)(1 - A_YY))` (Theorem 1(b)) |
| `motif_conservation_law` | Exact conservation law `Φ + B = 4P + 3Z` for `Φ := 3P - 3κ_g` (Theorem 1(c)) |
| `universal_vertex_channel_envelope` | Universal two-sided envelope `(11P - 1)/4 ≤ (11P - 3√(E_X E_Y))/4 ≤ Φ ≤ (11P + 3√(E_X E_Y))/4 ≤ (11P + 1)/4` (Theorem 1(d)) |
| `finite_anova_inner_product`, `finite_motif_B_decomp`, `finite_motif_anova_envelope` | First-principles Hoeffding–ANOVA orthogonality and end-to-end envelope instantiated on any finite state space `Fin S` (`S ≥ 1`) |

### `GenesisFormal/OrdinalCosine/Realizability.lean`
Backs Ordinal Cosine Realizability & Local–Global Decoupling (Proposition 1 and Theorems 1–3):

| Theorem | Result |
| :--- | :--- |
| `negative_type_mean_identity`, `separated_block_obstruction` | Exact negative-type mean cosine identity and universal `m_in ≥ m_out` obstruction (`0` separated block-constant realizations, Proposition 1) |
| `perron_zero_mean_centering`, `perron_strict_tier_separation` | Zero-mean Perron centering (`∑ μ_s = 0`) and strict cosine tier separation `c_s > 0 > c_out` for balanced `T`-tier block-constant matrices (Theorem 1(a–b)) |
| `centering_cut_nonpositivity` | Centering-cut spectral nonpositivity `∑_{s ≠ t} B_{st} ≤ -∑_s B_{ss} ≤ 0` and mean-tier bound `m_out ≤ -m_in / (T - 1)` (Theorem 2(a)) |
| `dual_sdp_diagonal_cap` | Solver-free dual-SDP diagonal cap `B_{ss} ≤ (1 - c)/(1 - c_s) · a · (B_{ss} + u_s)` (Theorem 2(b)) |
| `macro_energy_ceiling`, `single_uncapped_diagonal_bound`, `single_uncapped_macro_energy_ceiling` | Macro-energy ceilings `E_macro ≤ a` and `E_macro ≤ 1 / (1 + (1/a - 1) p_{s₀})` with single uncapped tier (Theorem 2(c)) |
| `copula_marginal_invariance` | Iso-spectral copula marginal invariance (`1/R`) and exact simultaneous collision probability `(1 + (R - 1) θ²)/R²` (Theorem 3(a–b)) |
| `efron_stein_degree4_sandwich` | Degree-4 Efron–Stein monotonicity sandwich `F₀ + β⁴ T_n ≤ F(β) ≤ F₀ + β² T_n` and bias inequality (Theorem 3(c)) |
| `radial_r2_attenuation` | Radial sign-scaling moments, pathwise unit-vector invariance, and exact `(1 + a_X²)(1 + a_Y²)` linear cross-prediction `R²` attenuation (Theorem 3(d)) |

### `GenesisFormal/SparseMomentSDP/ChordalBarriers.lean`
Backs Sparse Moment SDP Barriers over Paired Linear Orderings (Proposition 1 and Theorems 1–3):

| Theorem | Result |
| :--- | :--- |
| `mccormick_abs_z_le_one`, `mccormick_upper_bound`, `mccormick_origin_attains_l1_bound` | Universal McCormick LP degeneracy attaining the trivial `ℓ₁` bound `∑ |C_i|` at `x = y = 0` (Proposition 1) |
| `exchange_symmetry_quadratic_split`, `exchange_symmetry_psd_iff` | Exact exchange-symmetry quadratic identity and lossless `U = A + B ⪰ 0, V = A - B ⪰ 0` cone decomposition (eq. 2) |
| `wedge_star_cut_validity`, `wedge_polytope_bounds_and_redundant_cut`, `wedge_facet_sector_blindness` | Single-star `CUT₃` validity, `[-1, 1]` boundedness and algebraic redundancy of all-minus star cuts in `W_4`, and invariance under antisymmetric shifts `(U + Δ, V - Δ)` (Theorem 1) |
| `quadForm_sym3`, `sym3_pd_of_minors` | Universal Sylvester `3×3` strict positive-definiteness criterion via exact `L D Lᵀ` decomposition |
| `four_cycle_chord_infeasible_of_radical_triple` | Purely rational Schur radical-elimination infeasibility (`h > 0 ∧ D > 0 → ¬ ∃ c`) for induced 4-cycle closures (eqs. 9–10) |
| `harvey_wood_treewidth_m66_and_quadratic` | Exact Harvey–Wood treewidth `tw(L(K_m))` values at `m ∈ {4, 5, 66}` (`ω_min(66) = 1121`, `> 77.7×` cubic cost blowup) and universal `m² ≤ 4(tw(L(K_m)) + 1)` bound (Theorem 3(a)) |
| `w4_m4_in_S3`, `w4_m4_dual_Z_ldlt_and_strict_pd`, `w4_m4_not_globally_completable` | Kernel-checked exact-rational separation `W_4^(4) ∈ S_3(4) \ S_glob(4)`: all 8 stars, affine equalities, 12 wedge facets, 12 chord-lifted 4-cycle blocks, and 8 transversal-`K_3` blocks verified alongside `Z = L_Z diag(D_Z) L_Zᵀ ≻ 0` on `E(L(K_4))` with `⟨Z, U⟩ = -78659087 / 500000000 < 0` (Theorem 2) |

## Build & Axiom Check

```sh
cd formal
lake exe cache get
lake build
lake env lean check_axioms.lean
```

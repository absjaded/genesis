import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic

/-!
# Chordality, Transversal-Triangle, and Induced-Cycle Barriers in Sparse Moment SDPs

Machine-checked proofs of the algebraic, polyhedral, spectral, and combinatorial
barriers for sparse degree-2 moment SDPs on the line graph `L(K_m)` over paired
linear orderings, together with a kernel-checked exact-rational certificate
separating the maximal-clique + wedge-facet + 4-cycle relaxation `S_3(4)` from
global PSD completability `S_glob(4)`:

1. **Universal McCormick LP collapse (Proposition 1):**
   * `mccormick_abs_z_le_one`, `mccormick_upper_bound`,
     `mccormick_origin_attains_l1_bound`.
2. **Exchange-symmetry sector block diagonalization (eq. (2)):**
   * `exchange_symmetry_quadratic_split`, `exchange_symmetry_psd_iff`.
3. **4-label wedge polytope `W_4` and sector blindness (Theorem 1):**
   * `wedge_star_cut_validity`, `wedge_polytope_bounds_and_redundant_cut`,
     `wedge_facet_sector_blindness`.
4. **Sylvester 3×3 PD criterion, 4-cycle Schur radical elimination, and
   Harvey–Wood treewidth (eqs. (9)–(10), Theorem 3(a)):**
   * `sym3_pd_of_minors`, `four_cycle_chord_infeasible_of_radical_triple`,
     `harvey_wood_treewidth_m66_and_quadratic`.
5. **Kernel-checked exact-rational `m = 4` separation certificate
   `W_4^(4) ∈ S_3(4) \ S_glob(4)` (Theorem 2):**
   * `w4_m4_in_S3` — exact symmetry, affine equalities, 12 wedge facets, and
     strict positive definiteness of all 28 `3×3` blocks (8 stars, 12
     chord-lifted 4-cycle blocks, and 8 transversal-`K_3` blocks).
   * `w4_m4_dual_Z_ldlt_and_strict_pd` — exact rational `L D Lᵀ` factorization
     of the dual certificate `Z ≻ 0` supported strictly on `E(L(K_4))`.
   * `w4_m4_not_globally_completable` — for every globally PSD matrix
     `Ũ : Fin 6 → Fin 6 → ℝ` agreeing with `W_4^(4)` on `E(L(K_4))`,
     `0 ≤ ⟨Z, Ũ⟩ = -78659087 / 500000000 < 0`, yielding a contradiction.
-/

namespace GenesisFormal.SparseMomentSDP

open Finset BigOperators

noncomputable section

/-! ## Section 1: Universal McCormick LP Collapse (Proposition 1) -/

section McCormickCollapse

/-- Standard four-inequality McCormick envelope on `x, y, z ∈ [-1, 1]`. -/
def inMcCormick (x y z : ℝ) : Prop :=
  x + y - 1 ≤ z ∧ -x - y - 1 ≤ z ∧ z ≤ x - y + 1 ∧ z ≤ -x + y + 1

/-- Every point in the McCormick envelope satisfies `|z| ≤ 1`. -/
theorem mccormick_abs_z_le_one {x y z : ℝ} (h : inMcCormick x y z) : |z| ≤ 1 := by
  rcases h with ⟨h1, h2, h3, h4⟩
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Any McCormick-feasible vector `z` obeys the trivial `ℓ₁` upper bound
`∑ C_i z_i ≤ ∑ |C_i|`. -/
theorem mccormick_upper_bound {ι : Type*} [Fintype ι] (C x y z : ι → ℝ)
    (h : ∀ i, inMcCormick (x i) (y i) (z i)) :
    ∑ i : ι, C i * z i ≤ ∑ i : ι, |C i| := by
  refine Finset.sum_le_sum fun i _ => ?_
  have hz : |z i| ≤ 1 := mccormick_abs_z_le_one (h i)
  calc
    C i * z i ≤ |C i * z i| := le_abs_self _
    _ = |C i| * |z i| := abs_mul (C i) (z i)
    _ ≤ |C i| * 1 := mul_le_mul_of_nonneg_left hz (abs_nonneg _)
    _ = |C i| := mul_one _

/-- **Proposition 1 (Universal McCormick LP Degeneracy):**
At the barycenter `x = y = 0` (which lies inside `LO_m × LO_m` and therefore satisfies
every valid linear inequality imposed separately on `x` and `y`), there exists a
McCormick-feasible `z` attaining the exact trivial `ℓ₁` bound `∑ |C_i|`. -/
theorem mccormick_origin_attains_l1_bound {ι : Type*} [Fintype ι] (C : ι → ℝ) :
    ∃ z : ι → ℝ, (∀ i, inMcCormick 0 0 (z i)) ∧ ∑ i : ι, C i * z i = ∑ i : ι, |C i| := by
  refine ⟨fun i => if 0 ≤ C i then 1 else -1, ?_, ?_⟩
  · intro i
    dsimp only [inMcCormick]
    split_ifs <;> norm_num
  · refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hC : 0 ≤ C i
    · simp only [hC, ↓reduceIte, mul_one, abs_of_nonneg hC]
    · push Not at hC
      have hnot : ¬ (0 ≤ C i) := not_le.mpr hC
      simp only [hnot, ↓reduceIte, abs_of_neg hC]
      ring

end McCormickCollapse

/-! ## Section 2: Exchange-Symmetry Sector Block Diagonalization (eq. (2)) -/

section ExchangeSymmetry

/-- Quadratic form `wᵀ M w` of a finite matrix `M : Fin n → Fin n → ℝ`. -/
def quadForm {n : ℕ} (M : Fin n → Fin n → ℝ) (w : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, w i * M i j * w j

/-- Quadratic form `(u, v)ᵀ [[A, B], [B, A]] (u, v)` of an exchange-symmetric
`2n × 2n` block matrix. -/
def blockQuad {n : ℕ} (A B : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  quadForm A u + (∑ i : Fin n, ∑ j : Fin n, u i * B i j * v j) +
  (∑ i : Fin n, ∑ j : Fin n, v i * B i j * u j) + quadForm A v

/-- **Exchange-Symmetry Quadratic Identity (eq. (2)):**
Conjugating `[[A, B], [B, A]]` by `Q = (1/√2)[[I, I], [I, -I]]` splits its
quadratic form identically into symmetric (`U = A + B`) and antisymmetric
(`V = A - B`) sectors. -/
theorem exchange_symmetry_quadratic_split {n : ℕ} (A B : Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ) :
    blockQuad A B u v =
      (1 / 2 : ℝ) * quadForm (fun i j => A i j + B i j) (fun i => u i + v i) +
      (1 / 2 : ℝ) * quadForm (fun i j => A i j - B i j) (fun i => u i - v i) := by
  simp only [blockQuad, quadForm, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- **Lossless `U`/`V` PSD Cone Decomposition (eq. (2)):**
`[[A, B], [B, A]] ⪰ 0` if and only if both `U = A + B ⪰ 0` and `V = A - B ⪰ 0`. -/
theorem exchange_symmetry_psd_iff {n : ℕ} (A B : Fin n → Fin n → ℝ) :
    (∀ u v : Fin n → ℝ, 0 ≤ blockQuad A B u v) ↔
      (∀ w : Fin n → ℝ, 0 ≤ quadForm (fun i j => A i j + B i j) w) ∧
      (∀ w : Fin n → ℝ, 0 ≤ quadForm (fun i j => A i j - B i j) w) := by
  constructor
  · intro h
    refine ⟨fun w => ?_, fun w => ?_⟩
    · have hww := h w w
      rw [exchange_symmetry_quadratic_split] at hww
      have hzero : quadForm (fun i j => A i j - B i j) (fun i => w i - w i) = 0 := by
        simp [quadForm]
      have htwo : quadForm (fun i j => A i j + B i j) (fun i => w i + w i) =
          4 * quadForm (fun i j => A i j + B i j) w := by
        simp only [quadForm, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [hzero, htwo] at hww
      linarith
    · have hwmw := h w (fun i => -w i)
      rw [exchange_symmetry_quadratic_split] at hwmw
      have hzero : quadForm (fun i j => A i j + B i j) (fun i => w i + -w i) = 0 := by
        simp [quadForm]
      have htwo : quadForm (fun i j => A i j - B i j) (fun i => w i - -w i) =
          4 * quadForm (fun i j => A i j - B i j) w := by
        simp only [quadForm, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [hzero, htwo] at hwmw
      linarith
  · rintro ⟨hU, hV⟩ u v
    rw [exchange_symmetry_quadratic_split]
    have h1 := hU (fun i => u i + v i)
    have h2 := hV (fun i => u i - v i)
    linarith

end ExchangeSymmetry

/-! ## Section 3: 4-Label Wedge Polytope `W_4` and Sector Blindness (Theorem 1) -/

section WedgePolytope

/-- **Single-Star Cut Validity (Theorem 1, necessity):**
For any sign triple `(x₁, x₂, x₃) ∈ {-1, +1}³`, the three wedge products
`w₁₂ = x₁ x₂`, `w₁₃ = x₁ x₃`, `w₂₃ = x₂ x₃` satisfy `w₁₂ w₁₃ w₂₃ = 1` and all
four `CUT₃` triangle inequalities. -/
theorem wedge_star_cut_validity {x1 x2 x3 : ℝ}
    (h1 : x1 = 1 ∨ x1 = -1) (h2 : x2 = 1 ∨ x2 = -1) (h3 : x3 = 1 ∨ x3 = -1) :
    let w12 := x1 * x2
    let w13 := x1 * x3
    let w23 := x2 * x3
    (w12 * w13 * w23 = 1) ∧
    (w12 + w13 - w23 ≤ 1) ∧
    (w12 - w13 + w23 ≤ 1) ∧
    (-w12 + w13 + w23 ≤ 1) ∧
    (-w12 - w13 - w23 ≤ 1) := by
  rcases h1 with rfl | rfl <;> rcases h2 with rfl | rfl <;> rcases h3 with rfl | rfl <;>
    norm_num

/-- **Boundedness and Redundancy of All-Minus Star Cuts in `W_4` (Theorem 1):**
From the 4 triangle transitivity equalities (eq. (5)) and the 12 single-star
one-minus-sign cut facets (eq. (7)) alone, every wedge coordinate automatically
lies in `[-1, 1]` and all 4 all-minus star cuts `-w_{a;bc} - w_{a;bd} - w_{a;cd} ≤ 1`
follow algebraically as redundant consequences. -/
theorem wedge_polytope_bounds_and_redundant_cut
    {w012 w013 w023 w102 w103 w123 w201 w203 w213 w301 w302 w312 : ℝ}
    -- 4 triangle transitivity equations
    (heq012 : w012 + w102 + w201 = 1)
    (heq013 : w013 + w103 + w301 = 1)
    (heq023 : w023 + w203 + w302 = 1)
    (heq123 : w123 + w213 + w312 = 1)
    -- Star 0 facets
    (hf0a : w012 + w013 - w023 ≤ 1) (hf0b : w012 - w013 + w023 ≤ 1)
    (hf0c : -w012 + w013 + w023 ≤ 1)
    -- Star 1 facets
    (hf1a : w102 + w103 - w123 ≤ 1) (hf1b : w102 - w103 + w123 ≤ 1)
    (hf1c : -w102 + w103 + w123 ≤ 1)
    -- Star 2 facets
    (hf2a : w201 + w203 - w213 ≤ 1) (hf2b : w201 - w203 + w213 ≤ 1)
    (hf2c : -w201 + w203 + w213 ≤ 1)
    -- Star 3 facets
    (hf3a : w301 + w302 - w312 ≤ 1) (hf3b : w301 - w302 + w312 ≤ 1)
    (hf3c : -w301 + w302 + w312 ≤ 1) :
    -- (1) All 12 coordinates lie in [-1, 1]
    ((-1 ≤ w012 ∧ w012 ≤ 1) ∧ (-1 ≤ w013 ∧ w013 ≤ 1) ∧ (-1 ≤ w023 ∧ w023 ≤ 1) ∧
     (-1 ≤ w102 ∧ w102 ≤ 1) ∧ (-1 ≤ w103 ∧ w103 ≤ 1) ∧ (-1 ≤ w123 ∧ w123 ≤ 1) ∧
     (-1 ≤ w201 ∧ w201 ≤ 1) ∧ (-1 ≤ w203 ∧ w203 ≤ 1) ∧ (-1 ≤ w213 ∧ w213 ≤ 1) ∧
     (-1 ≤ w301 ∧ w301 ≤ 1) ∧ (-1 ≤ w302 ∧ w302 ≤ 1) ∧ (-1 ≤ w312 ∧ w312 ≤ 1)) ∧
    -- (2) All 4 all-minus star cuts are redundant
    ((-w012 - w013 - w023 ≤ 1) ∧ (-w102 - w103 - w123 ≤ 1) ∧
     (-w201 - w203 - w213 ≤ 1) ∧ (-w301 - w302 - w312 ≤ 1)) := by
  have u012 : w012 ≤ 1 := by linarith only [hf0a, hf0b]
  have u013 : w013 ≤ 1 := by linarith only [hf0a, hf0c]
  have u023 : w023 ≤ 1 := by linarith only [hf0b, hf0c]
  have u102 : w102 ≤ 1 := by linarith only [hf1a, hf1b]
  have u103 : w103 ≤ 1 := by linarith only [hf1a, hf1c]
  have u123 : w123 ≤ 1 := by linarith only [hf1b, hf1c]
  have u201 : w201 ≤ 1 := by linarith only [hf2a, hf2b]
  have u203 : w203 ≤ 1 := by linarith only [hf2a, hf2c]
  have u213 : w213 ≤ 1 := by linarith only [hf2b, hf2c]
  have u301 : w301 ≤ 1 := by linarith only [hf3a, hf3b]
  have u302 : w302 ≤ 1 := by linarith only [hf3a, hf3c]
  have u312 : w312 ≤ 1 := by linarith only [hf3b, hf3c]
  refine ⟨⟨⟨by linarith only [heq012, u102, u201], u012⟩,
           ⟨by linarith only [heq013, u103, u301], u013⟩,
           ⟨by linarith only [heq023, u203, u302], u023⟩,
           ⟨by linarith only [heq012, u012, u201], u102⟩,
           ⟨by linarith only [heq013, u013, u301], u103⟩,
           ⟨by linarith only [heq123, u213, u312], u123⟩,
           ⟨by linarith only [heq012, u012, u102], u201⟩,
           ⟨by linarith only [heq023, u023, u302], u203⟩,
           ⟨by linarith only [heq123, u123, u312], u213⟩,
           ⟨by linarith only [heq013, u013, u103], u301⟩,
           ⟨by linarith only [heq023, u023, u203], u302⟩,
           ⟨by linarith only [heq123, u123, u213], u312⟩⟩, ?_⟩
  refine ⟨by linarith only [hf1a, hf2a, hf3a, heq012, heq013, heq023, heq123],
          by linarith only [hf0a, hf2b, hf3b, heq012, heq013, heq023, heq123],
          by linarith only [hf0b, hf1b, hf3c, heq012, heq013, heq023, heq123],
          by linarith only [hf0c, hf1c, hf2c, heq012, heq013, heq023, heq123]⟩

/-- **Wedge Facet Sector Blindness (Theorem 1, consequence):**
Because every 4-label wedge facet acts only on `A = (U + V) / 2`, any
antisymmetric shift `(U, V) ↦ (U + Δ, V - Δ)` leaves every single-star wedge
facet expression identically invariant while shifting the sector difference
`V - U` by `-2 Δ`. -/
theorem wedge_facet_sector_blindness
    (u12 u13 u23 v12 v13 v23 d12 d13 d23 : ℝ) :
    let a12 := (u12 + v12) / 2
    let a13 := (u13 + v13) / 2
    let a23 := (u23 + v23) / 2
    let a12' := ((u12 + d12) + (v12 - d12)) / 2
    let a13' := ((u13 + d13) + (v13 - d13)) / 2
    let a23' := ((u23 + d23) + (v23 - d23)) / 2
    (a12' + a13' - a23' = a12 + a13 - a23) ∧
    (a12' - a13' + a23' = a12 - a13 + a23) ∧
    (-a12' + a13' + a23' = -a12 + a13 + a23) ∧
    ((v12 - d12) - (u12 + d12) = (v12 - u12) - 2 * d12) := by
  refine ⟨by ring, by ring, by ring, by ring⟩

end WedgePolytope

/-! ## Section 4: 3×3 Sylvester Criterion, 4-Cycle Radical Elimination & Treewidth -/

section SpectralAndTreewidth

/-- Symmetric `3×3` matrix builder from upper-triangular entries `(a, b, c, d, e, f)`. -/
def sym3 (a b c d e f : ℝ) : Fin 3 → Fin 3 → ℝ
  | 0, 0 => a
  | 0, 1 => b
  | 0, 2 => c
  | 1, 0 => b
  | 1, 1 => d
  | 1, 2 => e
  | 2, 0 => c
  | 2, 1 => e
  | 2, 2 => f

/-- Expanded quadratic form of `sym3 a b c d e f`. -/
lemma quadForm_sym3 (a b c d e f : ℝ) (v : Fin 3 → ℝ) :
    quadForm (sym3 a b c d e f) v =
      a * v 0 ^ 2 + d * v 1 ^ 2 + f * v 2 ^ 2 +
      2 * b * v 0 * v 1 + 2 * c * v 0 * v 2 + 2 * e * v 1 * v 2 := by
  simp only [quadForm, Fin.sum_univ_three, sym3]
  ring

/-- **Sylvester 3×3 Strict Positive Definiteness Criterion (`L D Lᵀ` identity):**
If the three leading principal minors `Δ₁ = a`, `Δ₂ = a d - b²`, and
`Δ₃ = det(sym3 a b c d e f)` are strictly positive, then `sym3 a b c d e f` is
strictly positive definite over `ℝ`. -/
theorem sym3_pd_of_minors {a b c d e f : ℝ}
    (h1 : 0 < a)
    (h2 : 0 < a * d - b ^ 2)
    (h3 : 0 < a * (d * f - e ^ 2) - b * (b * f - c * e) + c * (b * e - c * d)) :
    (∀ v : Fin 3 → ℝ, 0 ≤ quadForm (sym3 a b c d e f) v) ∧
    (∀ v : Fin 3 → ℝ, (v 0 ≠ 0 ∨ v 1 ≠ 0 ∨ v 2 ≠ 0) → 0 < quadForm (sym3 a b c d e f) v) := by
  set Δ2 := a * d - b ^ 2 with hΔ2
  set Δ3 := a * (d * f - e ^ 2) - b * (b * f - c * e) + c * (b * e - c * d) with hΔ3
  have ha_ne : a ≠ 0 := ne_of_gt h1
  have hΔ2_ne : Δ2 ≠ 0 := ne_of_gt h2
  have hdecomp : ∀ v : Fin 3 → ℝ,
      quadForm (sym3 a b c d e f) v =
        (a * v 0 + b * v 1 + c * v 2) ^ 2 / a +
        (Δ2 * v 1 + (a * e - b * c) * v 2) ^ 2 / (a * Δ2) +
        (Δ3 / Δ2) * v 2 ^ 2 := by
    intro v
    rw [quadForm_sym3, hΔ2, hΔ3]
    have hΔ2'_ne : a * d - b ^ 2 ≠ 0 := by rwa [← hΔ2]
    have hden : a * (a * d - b ^ 2) ≠ 0 := mul_ne_zero ha_ne hΔ2'_ne
    field_simp [ha_ne, hΔ2'_ne, hden]
    ring
  refine ⟨fun v => ?_, fun v hv => ?_⟩
  · rw [hdecomp v]
    have t1 : 0 ≤ (a * v 0 + b * v 1 + c * v 2) ^ 2 / a := by positivity
    have t2 : 0 ≤ (Δ2 * v 1 + (a * e - b * c) * v 2) ^ 2 / (a * Δ2) := by positivity
    have t3 : 0 ≤ (Δ3 / Δ2) * v 2 ^ 2 := by positivity
    linarith
  · rw [hdecomp v]
    have t1 : 0 ≤ (a * v 0 + b * v 1 + c * v 2) ^ 2 / a := by positivity
    have t2 : 0 ≤ (Δ2 * v 1 + (a * e - b * c) * v 2) ^ 2 / (a * Δ2) := by positivity
    have t3 : 0 ≤ (Δ3 / Δ2) * v 2 ^ 2 := by positivity
    by_cases hv2 : v 2 ≠ 0
    · have ht3 : 0 < (Δ3 / Δ2) * v 2 ^ 2 := mul_pos (div_pos h3 h2) (sq_pos_of_ne_zero hv2)
      linarith
    · push Not at hv2
      by_cases hv1 : v 1 ≠ 0
      · have hnz : Δ2 * v 1 + (a * e - b * c) * v 2 ≠ 0 := by
          rw [hv2, mul_zero, add_zero]
          exact mul_ne_zero hΔ2_ne hv1
        have ht2 : 0 < (Δ2 * v 1 + (a * e - b * c) * v 2) ^ 2 / (a * Δ2) :=
          div_pos (sq_pos_of_ne_zero hnz) (mul_pos h1 h2)
        linarith
      · push Not at hv1
        have hv0 : v 0 ≠ 0 := by
          rcases hv with h0 | h1' | h2'
          · exact h0
          · exact absurd hv1 h1'
          · exact absurd hv2 h2'
        have hnz : a * v 0 + b * v 1 + c * v 2 ≠ 0 := by
          rw [hv1, hv2]; simp only [mul_zero, add_zero]
          exact mul_ne_zero ha_ne hv0
        have ht1 : 0 < (a * v 0 + b * v 1 + c * v 2) ^ 2 / a :=
          div_pos (sq_pos_of_ne_zero hnz) h1
        linarith

/-- Helper: if `sym3 d0 g01 c d1 g12 d2 ⪰ 0` with `d1 > 0`, then the chord `c`
must lie in the Schur interval `(c - g01*g12/d1)² ≤ (d0 - g01²/d1)(d2 - g12²/d1)`. -/
private lemma schur_chord_bound {d0 d1 d2 g01 g12 c : ℝ}
    (hd1 : 0 < d1)
    (hpsd : ∀ v : Fin 3 → ℝ, 0 ≤ quadForm (sym3 d0 g01 c d1 g12 d2) v) :
    (c - g01 * g12 / d1) ^ 2 ≤ (d0 - g01 ^ 2 / d1) * (d2 - g12 ^ 2 / d1) := by
  have hd1_ne : d1 ≠ 0 := ne_of_gt hd1
  set A := d0 - g01 ^ 2 / d1 with hA_def
  set B := c - g01 * g12 / d1 with hB_def
  set C := d2 - g12 ^ 2 / d1 with hC_def
  have hA_nn : 0 ≤ A := by
    have h := hpsd (fun i : Fin 3 => match i with | 0 => 1 | 1 => -g01 / d1 | 2 => 0)
    rw [quadForm_sym3] at h
    dsimp only at h
    have heq : d0 * 1 ^ 2 + d1 * (-g01 / d1) ^ 2 + d2 * 0 ^ 2 +
        2 * g01 * 1 * (-g01 / d1) + 2 * c * 1 * 0 + 2 * g12 * (-g01 / d1) * 0 = A := by
      rw [hA_def]; field_simp [hd1_ne]; ring
    linarith
  have hquad : ∀ t : ℝ, 0 ≤ A * t ^ 2 + 2 * B * t + C := by
    intro t
    have h := hpsd (fun i : Fin 3 => match i with | 0 => t | 1 => -(g01 * t + g12) / d1 | 2 => 1)
    rw [quadForm_sym3] at h
    dsimp only at h
    have heq : d0 * t ^ 2 + d1 * (-(g01 * t + g12) / d1) ^ 2 + d2 * 1 ^ 2 +
        2 * g01 * t * (-(g01 * t + g12) / d1) + 2 * c * t * 1 +
        2 * g12 * (-(g01 * t + g12) / d1) * 1 = A * t ^ 2 + 2 * B * t + C := by
      rw [hA_def, hB_def, hC_def]; field_simp [hd1_ne]; ring
    linarith
  by_cases hA0 : A = 0
  · have hB0 : B = 0 := by
      by_contra hBne
      have h := hquad (-(C + 1) / (2 * B))
      rw [hA0] at h
      have h2B : 2 * B ≠ 0 := mul_ne_zero two_ne_zero hBne
      have hsimp : 0 * (-(C + 1) / (2 * B)) ^ 2 + 2 * B * (-(C + 1) / (2 * B)) + C = -1 := by
        field_simp [h2B]; ring
      linarith
    rw [hB0, hA0]; norm_num
  · have hA_pos : 0 < A := lt_of_le_of_ne hA_nn (Ne.symm hA0)
    have hmin := hquad (-B / A)
    have hsimp : A * (-B / A) ^ 2 + 2 * B * (-B / A) + C = C - B ^ 2 / A := by
      field_simp [hA0]; ring
    rw [hsimp] at hmin
    have hmul := mul_nonneg (le_of_lt hA_pos) hmin
    have hsimp2 : A * (C - B ^ 2 / A) = A * C - B ^ 2 := by
      field_simp [hA0]
    linarith

/-- **4-Cycle Purely Rational Radical-Elimination Infeasibility (eqs. (9)–(10)):**
If the rational radical-elimination triple satisfies `δ > 0`, `h > 0`, and
`D = h² - 4 r₁ r₂ > 0` (with `d₁, d₃ > 0` and `r₁, r₂ ≥ 0`), then NO real chord
`c : ℝ` can make both 3×3 4-cycle blocks simultaneously PSD. -/
theorem four_cycle_chord_infeasible_of_radical_triple
    {d0 d1 d2 d3 g01 g12 g23 g30 : ℝ}
    (hd1 : 0 < d1) (hd3 : 0 < d3)
    (hr1 : 0 ≤ (d0 - g01 ^ 2 / d1) * (d2 - g12 ^ 2 / d1))
    (hr2 : 0 ≤ (d0 - g30 ^ 2 / d3) * (d2 - g23 ^ 2 / d3))
    (h_pos : 0 < |g30 * g23 / d3 - g01 * g12 / d1| ^ 2 -
      (d0 - g01 ^ 2 / d1) * (d2 - g12 ^ 2 / d1) -
      (d0 - g30 ^ 2 / d3) * (d2 - g23 ^ 2 / d3))
    (hD_pos : 0 < (|g30 * g23 / d3 - g01 * g12 / d1| ^ 2 -
        (d0 - g01 ^ 2 / d1) * (d2 - g12 ^ 2 / d1) -
        (d0 - g30 ^ 2 / d3) * (d2 - g23 ^ 2 / d3)) ^ 2 -
      4 * ((d0 - g01 ^ 2 / d1) * (d2 - g12 ^ 2 / d1)) *
          ((d0 - g30 ^ 2 / d3) * (d2 - g23 ^ 2 / d3))) :
    ¬ ∃ c : ℝ,
      (∀ v : Fin 3 → ℝ, 0 ≤ quadForm (sym3 d0 g01 c d1 g12 d2) v) ∧
      (∀ v : Fin 3 → ℝ, 0 ≤ quadForm (sym3 d0 g30 c d3 g23 d2) v) := by
  rintro ⟨c, hM1, hM2⟩
  set c1 := g01 * g12 / d1
  set c2 := g30 * g23 / d3
  set r1 := (d0 - g01 ^ 2 / d1) * (d2 - g12 ^ 2 / d1)
  set r2 := (d0 - g30 ^ 2 / d3) * (d2 - g23 ^ 2 / d3)
  set δ := |c2 - c1|
  set h := δ ^ 2 - r1 - r2
  have hb1 : (c - c1) ^ 2 ≤ r1 := schur_chord_bound hd1 hM1
  have hb2 : (c - c2) ^ 2 ≤ r2 := schur_chord_bound hd3 hM2
  have ha1 : |c - c1| ≤ Real.sqrt r1 := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hb1
  have ha2 : |c2 - c| ≤ Real.sqrt r2 := by
    rw [abs_sub_comm, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hb2
  have htri : δ ≤ Real.sqrt r1 + Real.sqrt r2 := by
    have hsplit : c2 - c1 = (c2 - c) + (c - c1) := by ring
    calc
      δ = |(c2 - c) + (c - c1)| := by rw [← hsplit]
      _ ≤ |c2 - c| + |c - c1| := abs_add_le _ _
      _ ≤ Real.sqrt r2 + Real.sqrt r1 := add_le_add ha2 ha1
      _ = Real.sqrt r1 + Real.sqrt r2 := add_comm _ _
  have hsq1 : δ ^ 2 ≤ (Real.sqrt r1 + Real.sqrt r2) ^ 2 := by
    have hδ_nn : 0 ≤ δ := abs_nonneg _
    nlinarith [htri, hδ_nn]
  have hsq_exp : (Real.sqrt r1 + Real.sqrt r2) ^ 2 =
      r1 + r2 + 2 * Real.sqrt r1 * Real.sqrt r2 := by
    have hs1 : Real.sqrt r1 ^ 2 = r1 := Real.sq_sqrt hr1
    have hs2 : Real.sqrt r2 ^ 2 = r2 := Real.sq_sqrt hr2
    nlinarith [hs1, hs2]
  have hh_le : h ≤ 2 * Real.sqrt r1 * Real.sqrt r2 := by
    linarith [hsq1, hsq_exp]
  have hsq2 : h ^ 2 ≤ (2 * Real.sqrt r1 * Real.sqrt r2) ^ 2 := by
    nlinarith [hh_le, h_pos]
  have hsq2_exp : (2 * Real.sqrt r1 * Real.sqrt r2) ^ 2 = 4 * r1 * r2 := by
    have hs1 : Real.sqrt r1 ^ 2 = r1 := Real.sq_sqrt hr1
    have hs2 : Real.sqrt r2 ^ 2 = r2 := Real.sq_sqrt hr2
    have : (2 * Real.sqrt r1 * Real.sqrt r2) ^ 2 = 4 * Real.sqrt r1 ^ 2 * Real.sqrt r2 ^ 2 := by
      ring
    rw [this, hs1, hs2]
  linarith [hsq2, hsq2_exp, hD_pos]

/-- Exact Harvey–Wood treewidth / pathwidth formula for the line graph `L(K_m)` (eq. (11)):
`tw(L(K_m)) = ⌊(m - 1) / 2⌋ * ⌈(m - 1) / 2⌉ + m - 2`. -/
def twLKm (m : ℕ) : ℕ := ((m - 1) / 2) * (m / 2) + m - 2

/-- **Theorem 3(a) (Harvey–Wood Treewidth Barrier on `L(K_m)`):**
1. Exact benchmark evaluations at `m ∈ {4, 5, 66}` (`ω_min(66) = 1121`),
2. Cubic SDP-factorization cost proxy exceeds `77.7×` star blocks at `m = 66`,
3. Universal quadratic lower bound `m² ≤ 4 (tw(L(K_m)) + 1)` for every `m ≥ 4`. -/
theorem harvey_wood_treewidth_m66_and_quadratic :
    (twLKm 4 = 4 ∧ twLKm 5 = 7 ∧ twLKm 66 = 1120 ∧ twLKm 66 + 1 = 1121) ∧
    (777 * (2 * 66 * 65 ^ 3) < 10 * (2 * (twLKm 66 + 1) ^ 3)) ∧
    (∀ m : ℕ, 4 ≤ m → m ^ 2 ≤ 4 * (twLKm m + 1)) := by
  refine ⟨by norm_num [twLKm], by norm_num [twLKm], ?_⟩
  intro m hm
  rcases Nat.even_or_odd' m with ⟨k, rfl | rfl⟩
  · have hk : 2 ≤ k := by omega
    obtain ⟨k', rfl⟩ := Nat.exists_eq_add_of_le' hk
    have htw : twLKm (2 * (k' + 2)) = (k' + 1) * (k' + 2) + 2 * k' + 2 := by
      unfold twLKm
      have h1 : (2 * (k' + 2) - 1) / 2 = k' + 1 := by omega
      have h2 : (2 * (k' + 2)) / 2 = k' + 2 := by omega
      rw [h1, h2]; omega
    rw [htw]
    nlinarith
  · have hk : 2 ≤ k := by omega
    obtain ⟨k', rfl⟩ := Nat.exists_eq_add_of_le' hk
    have htw : twLKm (2 * (k' + 2) + 1) = (k' + 2) * (k' + 2) + 2 * k' + 3 := by
      unfold twLKm
      have h1 : (2 * (k' + 2) + 1 - 1) / 2 = k' + 2 := by omega
      have h2 : (2 * (k' + 2) + 1) / 2 = k' + 2 := by omega
      rw [h1, h2]; omega
    rw [htw]
    nlinarith

end SpectralAndTreewidth

/-! ## Section 5: Kernel-Checked Exact-Rational `m = 4` Separation Certificate

We verify strictly inside the Lean kernel (zero `native_decide`, zero custom
axioms) that the exact rational witness `W_4^(4)` satisfies every constraint of
`S_3(4)` (all 8 star blocks, all affine equalities, all 12 wedge facets, all 12
chord-lifted 4-cycle blocks, and all 8 transversal-`K_3` blocks) yet fails global
PSD completion on `L(K_4)` via an explicit strictly PD dual matrix `Z ≻ 0`
factored as `Z = L_Z diag(D_Z) L_Zᵀ` with `⟨Z, U⟩ = -78659087 / 500000000 < 0`. -/

section ExactM4Certificate

/-- Canonical edge adjacency predicate on `L(K_4)` (edges indexed `0..5` as
`(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)`); the three disjoint non-edge pairs are
`{0, 5}`, `{1, 4}`, and `{2, 3}`. -/
def isLK4AdjOrDiag (i j : Fin 6) : Prop :=
  ¬ ((i = 0 ∧ j = 5) ∨ (i = 5 ∧ j = 0) ∨
     (i = 1 ∧ j = 4) ∨ (i = 4 ∧ j = 1) ∨
     (i = 2 ∧ j = 3) ∨ (i = 3 ∧ j = 2))

/-- Oriented-star-to-global mapping (eqs. (3)–(4)) on `L(K_4)`, setting the 3
disjoint non-edge pairs to `0`. -/
def starToGlobal4 (S : Fin 4 → Fin 3 → Fin 3 → ℝ) : Fin 6 → Fin 6 → ℝ
  | 0, 0 => S 0 0 0
  | 0, 1 => S 0 0 1
  | 0, 2 => S 0 0 2
  | 0, 3 => -S 1 0 1
  | 0, 4 => -S 1 0 2
  | 0, 5 => 0
  | 1, 0 => S 0 0 1
  | 1, 1 => S 0 1 1
  | 1, 2 => S 0 1 2
  | 1, 3 => S 2 0 1
  | 1, 4 => 0
  | 1, 5 => -S 2 0 2
  | 2, 0 => S 0 0 2
  | 2, 1 => S 0 1 2
  | 2, 2 => S 0 2 2
  | 2, 3 => 0
  | 2, 4 => S 3 0 1
  | 2, 5 => S 3 0 2
  | 3, 0 => -S 1 0 1
  | 3, 1 => S 2 0 1
  | 3, 2 => 0
  | 3, 3 => S 1 1 1
  | 3, 4 => S 1 1 2
  | 3, 5 => -S 2 1 2
  | 4, 0 => -S 1 0 2
  | 4, 1 => 0
  | 4, 2 => S 3 0 1
  | 4, 3 => S 1 1 2
  | 4, 4 => S 1 2 2
  | 4, 5 => S 3 1 2
  | 5, 0 => 0
  | 5, 1 => -S 2 0 2
  | 5, 2 => S 3 0 2
  | 5, 3 => -S 2 1 2
  | 5, 4 => S 3 1 2
  | 5, 5 => S 2 2 2

/-- Exact rational `U`-sector star blocks of `W_4^(4)`. -/
def w4U : Fin 4 → Fin 3 → Fin 3 → ℝ
  | 0 => sym3 (19973 / 10000) (17841 / 10000) (9971 / 5000)
              (17889 / 10000) (18109 / 10000) (9981 / 5000)
  | 1 => sym3 (19973 / 10000) (2051 / 2500) (19441 / 10000)
              (4761 / 5000) (1639 / 2500) (9793 / 5000)
  | 2 => sym3 (17889 / 10000) (-2157 / 2000) (691 / 2000)
              (4761 / 5000) (-6753 / 10000) (3961 / 5000)
  | 3 => sym3 (9981 / 5000) (-481 / 250) (-1731 / 2500)
              (9793 / 5000) (453 / 500) (3961 / 5000)

/-- Exact rational `V`-sector star blocks of `W_4^(4)`. -/
def w4V : Fin 4 → Fin 3 → Fin 3 → ℝ
  | 0 => sym3 (27 / 10000) (-13 / 10000) (-3 / 2500)
              (2111 / 10000) (-219 / 10000) (19 / 5000)
  | 1 => sym3 (27 / 10000) (4 / 625) (-21 / 10000)
              (5239 / 5000) (97 / 500) (207 / 5000)
  | 2 => sym3 (2111 / 10000) (4689 / 10000) (5043 / 10000)
              (5239 / 5000) (11227 / 10000) (6039 / 5000)
  | 3 => sym3 (19 / 5000) (-11 / 1000) (67 / 1250)
              (207 / 5000) (-203 / 1000) (6039 / 5000)

/-- Exact rational shared-chord values for the 3 induced 4-cycles in `U` and `V`. -/
def w4ChordU05 : ℝ := -3707 / 5000
def w4ChordU14 : ℝ := -4109 / 2500
def w4ChordV05 : ℝ := 37 / 10000
def w4ChordV14 : ℝ := 859 / 10000

/-- Chord-lifted `3×3` 4-cycle triangle block `[[d0, g01, c], [g01, d1, g12], [c, g12, d2]]`. -/
def cycleBlock4 (S : Fin 4 → Fin 3 → Fin 3 → ℝ) (e0 e1 e2 : Fin 6) (c : ℝ) :
    Fin 3 → Fin 3 → ℝ :=
  let M := starToGlobal4 S
  sym3 (M e0 e0) (M e0 e1) c (M e1 e1) (M e1 e2) (M e2 e2)

/-- Transversal-`K_3` `3×3` block on canonical edge indices `(e0, e1, e2)`. -/
def transK3Block4 (S : Fin 4 → Fin 3 → Fin 3 → ℝ) (e0 e1 e2 : Fin 6) :
    Fin 3 → Fin 3 → ℝ :=
  let M := starToGlobal4 S
  sym3 (M e0 e0) (M e0 e1) (M e0 e2) (M e1 e1) (M e1 e2) (M e2 e2)

/-- Exact rational dual certificate `Z ≻ 0` on `L(K_4)` vanishing on all 3
disjoint edge pairs `(0, 5)`, `(1, 4)`, `(2, 3)`. -/
def w4DualZ : Fin 6 → Fin 6 → ℝ
  | 0, 0 => 8671 / 100000
  | 0, 1 => -9569 / 100000
  | 0, 2 => 7457 / 100000
  | 0, 3 => -1999 / 100000
  | 0, 4 => 2313 / 25000
  | 0, 5 => 0
  | 1, 0 => -9569 / 100000
  | 1, 1 => 22593 / 100000
  | 1, 2 => -44 / 625
  | 1, 3 => 18207 / 100000
  | 1, 4 => 0
  | 1, 5 => -633 / 4000
  | 2, 0 => 7457 / 100000
  | 2, 1 => -44 / 625
  | 2, 2 => 6729 / 100000
  | 2, 3 => 0
  | 2, 4 => 367 / 4000
  | 2, 5 => -1723 / 100000
  | 3, 0 => -1999 / 100000
  | 3, 1 => 18207 / 100000
  | 3, 2 => 0
  | 3, 3 => 22177 / 100000
  | 3, 4 => 1477 / 12500
  | 3, 5 => -21407 / 100000
  | 4, 0 => 2313 / 25000
  | 4, 1 => 0
  | 4, 2 => 367 / 4000
  | 4, 3 => 1477 / 12500
  | 4, 4 => 153 / 800
  | 4, 5 => -13843 / 100000
  | 5, 0 => 0
  | 5, 1 => -633 / 4000
  | 5, 2 => -1723 / 100000
  | 5, 3 => -21407 / 100000
  | 5, 4 => -13843 / 100000
  | 5, 5 => 10653 / 50000

/-- Exact rational unit lower-triangular factor `L_Z` in `Z = L_Z diag(D_Z) L_Zᵀ`. -/
def w4DualL : Fin 6 → Fin 6 → ℝ
  | 0, 0 => 1
  | 1, 0 => -9569 / 8671
  | 1, 1 => 1
  | 2, 0 => 7457 / 8671
  | 2, 1 => 10312193 / 104338142
  | 2, 2 => 1
  | 3, 0 => -1999 / 8671
  | 3, 1 => 69372233 / 52169071
  | 3, 2 => 14365273808 / 20710129101
  | 3, 3 => 1
  | 4, 0 => 9252 / 8671
  | 4, 1 => 44266194 / 52169071
  | 4, 2 => 21830503118 / 20710129101
  | 4, 3 => 587029041491 / 888540607412
  | 4, 4 => 1
  | 5, 0 => 0
  | 5, 1 => -137218575 / 104338142
  | 5, 2 => -16584164441 / 20710129101
  | 5, 3 => -327907181803 / 444270303706
  | 5, 4 => -17848926106220 / 48700050369249
  | 5, 5 => 1
  | _, _ => 0

/-- Exact rational strictly positive diagonal pivots `D_Z` in `Z = L_Z diag(D_Z) L_Zᵀ`. -/
def w4DualD : Fin 6 → ℝ
  | 0 => 8671 / 100000
  | 1 => 52169071 / 433550000
  | 2 => 20710129101 / 10433814200000
  | 3 => 222135151853 / 64719153440625
  | 4 => 48700050369249 / 22213515185300000
  | 5 => 1829973546430159 / 1217501259231225000

/-- Helper: strict PDness of all 8 star blocks of `W_4^(4)`. -/
private lemma w4_stars_psd :
    (∀ a : Fin 4, ∀ v : Fin 3 → ℝ, 0 ≤ quadForm (w4U a) v) ∧
    (∀ a : Fin 4, ∀ v : Fin 3 → ℝ, 0 ≤ quadForm (w4V a) v) := by
  constructor <;> intro a
  · fin_cases a <;> dsimp only [w4U] <;>
      exact (sym3_pd_of_minors (by norm_num) (by norm_num) (by norm_num)).1
  · fin_cases a <;> dsimp only [w4V] <;>
      exact (sym3_pd_of_minors (by norm_num) (by norm_num) (by norm_num)).1

/-- Helper: strict PDness of all 12 chord-lifted 4-cycle blocks of `W_4^(4)`
(3 induced 4-cycles × 2 triangles × 2 sectors). -/
private lemma w4_cycles_psd :
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 3 5 w4ChordU05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 2 5 w4ChordU05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 4 5 w4ChordU05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 1 5 w4ChordU05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 1 3 4 w4ChordU14) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 1 2 4 w4ChordU14) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 3 5 w4ChordV05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 2 5 w4ChordV05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 4 5 w4ChordV05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 1 5 w4ChordV05) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 1 3 4 w4ChordV14) v) ∧
    (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 1 2 4 w4ChordV14) v) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    dsimp only [cycleBlock4, starToGlobal4, w4U, w4V,
      w4ChordU05, w4ChordU14, w4ChordV05, w4ChordV14, sym3] <;>
    exact (sym3_pd_of_minors (by norm_num) (by norm_num) (by norm_num)).1

/-- Helper: strict PDness of all 8 transversal-`K_3` blocks of `W_4^(4)`
(4 triples × 2 sectors). -/
private lemma w4_trans_k3_psd :
    (∀ v, 0 ≤ quadForm (transK3Block4 w4U 0 1 3) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4U 0 2 4) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4U 1 2 5) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4U 3 4 5) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4V 0 1 3) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4V 0 2 4) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4V 1 2 5) v) ∧
    (∀ v, 0 ≤ quadForm (transK3Block4 w4V 3 4 5) v) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    dsimp only [transK3Block4, starToGlobal4, w4U, w4V, sym3] <;>
    exact (sym3_pd_of_minors (by norm_num) (by norm_num) (by norm_num)).1

/-- **Theorem 2 (`m = 4` membership in `S_3(4)`):**
The exact rational witness `W_4^(4)` satisfies every constraint of `S_3(4)`:
(1) star-block symmetry, (2) all diagonal affine equalities (`U + V = 2` and
cross-star agreement), (3) all 4 triangle transitivity equalities, (4) all 12
4-label wedge facets on `A = (U + V) / 2`, (5) PSDness of all 8 star blocks,
(6) PSDness of all 12 chord-lifted 4-cycle blocks, and (7) PSDness of all 8
transversal-`K_3` blocks. -/
theorem w4_m4_in_S3 :
    -- (1) Star symmetry
    (∀ a : Fin 4, ∀ i j : Fin 3, w4U a i j = w4U a j i ∧ w4V a i j = w4V a j i) ∧
    -- (2) Diagonal affine equalities (all 6 edges, both orientations)
    (w4U 0 0 0 = w4U 1 0 0 ∧ w4U 0 0 0 + w4V 0 0 0 = 2 ∧ w4V 0 0 0 = w4V 1 0 0 ∧
     w4U 0 1 1 = w4U 2 0 0 ∧ w4U 0 1 1 + w4V 0 1 1 = 2 ∧ w4V 0 1 1 = w4V 2 0 0 ∧
     w4U 0 2 2 = w4U 3 0 0 ∧ w4U 0 2 2 + w4V 0 2 2 = 2 ∧ w4V 0 2 2 = w4V 3 0 0 ∧
     w4U 1 1 1 = w4U 2 1 1 ∧ w4U 1 1 1 + w4V 1 1 1 = 2 ∧ w4V 1 1 1 = w4V 2 1 1 ∧
     w4U 1 2 2 = w4U 3 1 1 ∧ w4U 1 2 2 + w4V 1 2 2 = 2 ∧ w4V 1 2 2 = w4V 3 1 1 ∧
     w4U 2 2 2 = w4U 3 2 2 ∧ w4U 2 2 2 + w4V 2 2 2 = 2 ∧ w4V 2 2 2 = w4V 3 2 2) ∧
    -- (3) All 4 triangle transitivity equations: A_a + A_b + A_c = 1
    ((w4U 0 0 1 + w4V 0 0 1 + w4U 1 0 1 + w4V 1 0 1 + w4U 2 0 1 + w4V 2 0 1) / 2 = 1 ∧
     (w4U 0 0 2 + w4V 0 0 2 + w4U 1 0 2 + w4V 1 0 2 + w4U 3 0 1 + w4V 3 0 1) / 2 = 1 ∧
     (w4U 0 1 2 + w4V 0 1 2 + w4U 2 0 2 + w4V 2 0 2 + w4U 3 0 2 + w4V 3 0 2) / 2 = 1 ∧
     (w4U 1 1 2 + w4V 1 1 2 + w4U 2 1 2 + w4V 2 1 2 + w4U 3 1 2 + w4V 3 1 2) / 2 = 1) ∧
    -- (4) All 12 4-label wedge facets on A = (U + V) / 2
    (∀ a : Fin 4,
      let w01 := (w4U a 0 1 + w4V a 0 1) / 2
      let w02 := (w4U a 0 2 + w4V a 0 2) / 2
      let w12 := (w4U a 1 2 + w4V a 1 2) / 2
      w01 + w02 - w12 ≤ 1 ∧ w01 - w02 + w12 ≤ 1 ∧ -w01 + w02 + w12 ≤ 1) ∧
    -- (5) All 8 star blocks PSD
    ((∀ a : Fin 4, ∀ v : Fin 3 → ℝ, 0 ≤ quadForm (w4U a) v) ∧
     (∀ a : Fin 4, ∀ v : Fin 3 → ℝ, 0 ≤ quadForm (w4V a) v)) ∧
    -- (6) All 12 chord-lifted 4-cycle blocks PSD
    ((∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 3 5 w4ChordU05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 2 5 w4ChordU05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 4 5 w4ChordU05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 0 1 5 w4ChordU05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 1 3 4 w4ChordU14) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4U 1 2 4 w4ChordU14) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 3 5 w4ChordV05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 2 5 w4ChordV05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 4 5 w4ChordV05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 0 1 5 w4ChordV05) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 1 3 4 w4ChordV14) v) ∧
     (∀ v, 0 ≤ quadForm (cycleBlock4 w4V 1 2 4 w4ChordV14) v)) ∧
    -- (7) All 8 transversal-K_3 blocks PSD
    ((∀ v, 0 ≤ quadForm (transK3Block4 w4U 0 1 3) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4U 0 2 4) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4U 1 2 5) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4U 3 4 5) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4V 0 1 3) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4V 0 2 4) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4V 1 2 5) v) ∧
     (∀ v, 0 ≤ quadForm (transK3Block4 w4V 3 4 5) v)) := by
  refine ⟨?_, ?_, ?_, ?_, w4_stars_psd, w4_cycles_psd, w4_trans_k3_psd⟩
  · intro a i j
    fin_cases a <;> fin_cases i <;> fin_cases j <;> simp [w4U, w4V, sym3]
  · simp only [w4U, w4V, sym3]; norm_num
  · simp only [w4U, w4V, sym3]; norm_num
  · intro a
    fin_cases a <;> simp only [w4U, w4V, sym3] <;> norm_num

/-- Exact rational entrywise `L D Lᵀ` factorization of the dual matrix `Z`. -/
private lemma w4DualZ_eq_ldlt :
    ∀ i j : Fin 6, w4DualZ i j = ∑ k : Fin 6, w4DualL i k * w4DualD k * w4DualL j k := by
  intro i j
  fin_cases i <;> fin_cases j <;>
    simp only [Fin.sum_univ_six, w4DualZ, w4DualL, w4DualD] <;> norm_num

/-- All six diagonal pivots of `Z = L_Z diag(D_Z) L_Zᵀ` are strictly positive. -/
private lemma w4DualD_pos : ∀ k : Fin 6, 0 < w4DualD k := by
  intro k
  fin_cases k <;> simp only [w4DualD] <;> norm_num

/-- **Exact Rational Dual Certificate `Z ≻ 0` on `L(K_4)` (Theorem 2):**
1. `Z` is supported strictly on `E(L(K_4))` (vanishing on all 3 disjoint pairs),
2. `Z = L_Z diag(D_Z) L_Zᵀ` entrywise with strictly positive pivots `D_Z > 0`,
3. `Z` is strictly positive definite over `ℝ` (`x ≠ 0 → 0 < xᵀ Z x`). -/
theorem w4_m4_dual_Z_ldlt_and_strict_pd :
    (∀ i j : Fin 6, ¬ isLK4AdjOrDiag i j → w4DualZ i j = 0) ∧
    (∀ i j : Fin 6, w4DualZ i j = ∑ k : Fin 6, w4DualL i k * w4DualD k * w4DualL j k) ∧
    (∀ k : Fin 6, 0 < w4DualD k) ∧
    (∀ x : Fin 6 → ℝ, (∃ i : Fin 6, x i ≠ 0) → 0 < quadForm w4DualZ x) := by
  have hzero : ∀ i j : Fin 6, ¬ isLK4AdjOrDiag i j → w4DualZ i j = 0 := by
    intro i j hnot
    rcases not_not.mp hnot with
      ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl
  refine ⟨hzero, w4DualZ_eq_ldlt, w4DualD_pos, ?_⟩
  intro x hx
  have hqf : quadForm w4DualZ x =
      ∑ k : Fin 6, w4DualD k * (∑ i : Fin 6, w4DualL i k * x i) ^ 2 := by
    calc
      quadForm w4DualZ x
          = ∑ i : Fin 6, ∑ j : Fin 6,
              ∑ k : Fin 6, w4DualD k * (w4DualL i k * x i) * (w4DualL j k * x j) := by
            simp only [quadForm]
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [w4DualZ_eq_ldlt i j, Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun k _ => ?_
            ring
      _ = ∑ k : Fin 6, ∑ i : Fin 6, ∑ j : Fin 6,
            w4DualD k * (w4DualL i k * x i) * (w4DualL j k * x j) := by
            trans (∑ i : Fin 6, ∑ k : Fin 6, ∑ j : Fin 6,
              w4DualD k * (w4DualL i k * x i) * (w4DualL j k * x j))
            · refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
            · exact Finset.sum_comm
      _ = ∑ k : Fin 6, w4DualD k * (∑ i : Fin 6, w4DualL i k * x i) ^ 2 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [sq, Finset.sum_mul]
            simp_rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            ring
  rw [hqf]
  have hterm_nn : ∀ k : Fin 6, 0 ≤ w4DualD k * (∑ i : Fin 6, w4DualL i k * x i) ^ 2 :=
    fun k => mul_nonneg (le_of_lt (w4DualD_pos k)) (sq_nonneg _)
  have hsum_nn : 0 ≤ ∑ k : Fin 6, w4DualD k * (∑ i : Fin 6, w4DualL i k * x i) ^ 2 :=
    Finset.sum_nonneg fun k _ => hterm_nn k
  refine lt_of_le_of_ne hsum_nn ?_
  intro hsum0
  have hall0 : ∀ k ∈ (Finset.univ : Finset (Fin 6)),
      w4DualD k * (∑ i : Fin 6, w4DualL i k * x i) ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => hterm_nn k)).mp hsum0.symm
  have hlin0 : ∀ k : Fin 6, ∑ i : Fin 6, w4DualL i k * x i = 0 := by
    intro k
    have hk := hall0 k (Finset.mem_univ k)
    have hDne : w4DualD k ≠ 0 := ne_of_gt (w4DualD_pos k)
    have hsq0 : (∑ i : Fin 6, w4DualL i k * x i) ^ 2 = 0 :=
      (mul_eq_zero.mp hk).resolve_left hDne
    exact sq_eq_zero_iff.mp hsq0
  -- Backward substitution using unit lower triangularity of `w4DualL`
  have h5 := hlin0 5
  have h4 := hlin0 4
  have h3 := hlin0 3
  have h2 := hlin0 2
  have h1 := hlin0 1
  have h0 := hlin0 0
  simp only [Fin.sum_univ_six, w4DualL, zero_mul, one_mul, zero_add, add_zero] at h5 h4 h3 h2 h1 h0
  have hx5 : x 5 = 0 := h5
  have hx4 : x 4 = 0 := by rw [hx5] at h4; linarith
  have hx3 : x 3 = 0 := by rw [hx5, hx4] at h3; linarith
  have hx2 : x 2 = 0 := by rw [hx5, hx4, hx3] at h2; linarith
  have hx1 : x 1 = 0 := by rw [hx5, hx4, hx3, hx2] at h1; linarith
  have hx0 : x 0 = 0 := by rw [hx4, hx3, hx2, hx1] at h0; linarith
  rcases hx with ⟨i, hi⟩
  fin_cases i <;> exact hi (by assumption)

/-- **Theorem 2 (`W_4^(4) ∉ S_glob(4)`, Kernel-Checked Strict Global Non-Completability):**
No globally PSD matrix `Ũ : Fin 6 → Fin 6 → ℝ` can agree with `W_4^(4)`'s `U`-sector
entries on all 6 diagonals and 12 adjacent edge pairs of `L(K_4)`. Together with
`w4_m4_in_S3`, this certifies `S_3(4) ⊃neq S_glob(4)` strictly inside the Lean kernel. -/
theorem w4_m4_not_globally_completable :
    ¬ ∃ Utilde : Fin 6 → Fin 6 → ℝ,
      (∀ v : Fin 6 → ℝ, 0 ≤ quadForm Utilde v) ∧
      (∀ i j : Fin 6, isLK4AdjOrDiag i j → Utilde i j = starToGlobal4 w4U i j) := by
  rintro ⟨Utilde, hpsd, hagree⟩
  -- Lower bound: `0 ≤ ⟨Z, Ũ⟩` via exact `Z = L_Z diag(D_Z) L_Zᵀ`
  have hnonneg : 0 ≤ ∑ i : Fin 6, ∑ j : Fin 6, w4DualZ i j * Utilde i j := by
    have hrew : ∑ i : Fin 6, ∑ j : Fin 6, w4DualZ i j * Utilde i j =
        ∑ k : Fin 6, w4DualD k * quadForm Utilde (fun i => w4DualL i k) := by
      calc
        ∑ i : Fin 6, ∑ j : Fin 6, w4DualZ i j * Utilde i j
            = ∑ i : Fin 6, ∑ j : Fin 6,
                ∑ k : Fin 6, w4DualD k * (w4DualL i k * Utilde i j * w4DualL j k) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              rw [w4DualZ_eq_ldlt i j, Finset.sum_mul]
              refine Finset.sum_congr rfl fun k _ => ?_
              ring
        _ = ∑ k : Fin 6, ∑ i : Fin 6, ∑ j : Fin 6,
              w4DualD k * (w4DualL i k * Utilde i j * w4DualL j k) := by
              trans (∑ i : Fin 6, ∑ k : Fin 6, ∑ j : Fin 6,
                w4DualD k * (w4DualL i k * Utilde i j * w4DualL j k))
              · refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
              · exact Finset.sum_comm
        _ = ∑ k : Fin 6, w4DualD k * quadForm Utilde (fun i => w4DualL i k) := by
              refine Finset.sum_congr rfl fun k _ => ?_
              simp only [quadForm, Finset.mul_sum]
    rw [hrew]
    exact Finset.sum_nonneg fun k _ =>
      mul_nonneg (le_of_lt (w4DualD_pos k)) (hpsd (fun i => w4DualL i k))
  -- Exact evaluation: `⟨Z, Ũ⟩ = ⟨Z, U_W4⟩ = -78659087 / 500000000`
  have hzero : ∀ i j : Fin 6, ¬ isLK4AdjOrDiag i j → w4DualZ i j = 0 :=
    w4_m4_dual_Z_ldlt_and_strict_pd.1
  have heq_inner : ∑ i : Fin 6, ∑ j : Fin 6, w4DualZ i j * Utilde i j =
      ∑ i : Fin 6, ∑ j : Fin 6, w4DualZ i j * starToGlobal4 w4U i j := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    by_cases hadj : isLK4AdjOrDiag i j
    · rw [hagree i j hadj]
    · rw [hzero i j hadj, zero_mul, zero_mul]
  have hval : ∑ i : Fin 6, ∑ j : Fin 6, w4DualZ i j * starToGlobal4 w4U i j =
      (-78659087 : ℝ) / 500000000 := by
    simp only [Fin.sum_univ_six, w4DualZ, starToGlobal4, w4U, sym3]
    norm_num
  linarith

end ExactM4Certificate

end

end GenesisFormal.SparseMomentSDP

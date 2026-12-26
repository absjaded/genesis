import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic

/-!
# Geometric and Spectral Realizability of Ordinal Cosine Embeddings

Machine-checked Lean 4 proofs (`0 sorry`, standard axioms only) of the universal
algebraic and spectral laws governing ordinal cosine embeddings:

1. **Separated-block negative-type obstruction (Proposition 1):**
   `2 d̄_ab - d̄_aa - d̄_bb = ‖μ_a - μ_b‖₂² ≥ 0`, ruling out any separated-block
   order with `{a, b} ≺ {a, a}` and `{a, b} ≺ {b, b}` across all dimensions `d`.
2. **Perron micro-collision centering & strict tier separation (Theorem 1(a, b)):**
   Exact `p`-weighted zero-mean centering and deterministic non-overlapping tier
   intervals for all circular mark inner products `m₁, m₂ ∈ [-1, 1]`.
3. **Mass-free centering-cut nonpositivity, dual-SDP cap, & macro-energy ceilings
   (Theorem 2(a, b, c)):** Exact bipartition cut identity, weak-duality diagonal
   cap principle, uniform macro-energy ceiling `β_mac ≤ a`, and the single-uncapped
   state ceiling `β_mac ≤ 1 / (1 + (a⁻¹ - 1) p_{s₀})`.
4. **Iso-spectral `(θ, β)` copula invariance, degree-4 Efron–Stein sandwich, and
   radial cross-prediction `R²` attenuation (Theorem 3(a, c, d)).**
-/

namespace GenesisFormal.OrdinalCosine

open scoped BigOperators

noncomputable section

section NegativeTypeObstruction

/-- **Mean-Embedding Negative-Type Identity (eq. (1)):**
For conditional mean vectors `μ_a, μ_b ∈ ℝ^d` with `d̄_ab = 1 - ⟨μ_a, μ_b⟩`,
`2 d̄_ab - d̄_aa - d̄_bb = ‖μ_a - μ_b‖₂² ≥ 0`. -/
theorem negative_type_mean_identity {d : ℕ} (μa μb : Fin d → ℝ)
    {daa dbb dab : ℝ}
    (hdaa : daa = 1 - ∑ k : Fin d, μa k * μa k)
    (hdbb : dbb = 1 - ∑ k : Fin d, μb k * μb k)
    (hdab : dab = 1 - ∑ k : Fin d, μa k * μb k) :
    2 * dab - daa - dbb = ∑ k : Fin d, (μa k - μb k) ^ 2 ∧
    0 ≤ 2 * dab - daa - dbb := by
  have hsum : ∑ k : Fin d, (μa k - μb k) ^ 2 =
      (∑ k : Fin d, μa k * μa k) - 2 * (∑ k : Fin d, μa k * μb k) +
      (∑ k : Fin d, μb k * μb k) := by
    have hexp : ∀ k : Fin d, (μa k - μb k) ^ 2 = μa k * μa k - 2 * (μa k * μb k) + μb k * μb k :=
      fun k => by ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have heq : 2 * dab - daa - dbb = ∑ k : Fin d, (μa k - μb k) ^ 2 := by
    rw [hdaa, hdbb, hdab, hsum]; ring
  refine ⟨heq, ?_⟩
  rw [heq]
  exact Finset.sum_nonneg fun k _ => sq_nonneg _

/-- **Proposition 1 (Separated-Block Negative-Type Obstruction):**
No conditional mean vectors `μ_a, μ_b ∈ ℝ^d` (in any ambient dimension `d`) can
satisfy `d̄_ab < d̄_aa` and `d̄_ab < d̄_bb` simultaneously. -/
theorem separated_block_obstruction {d : ℕ} (μa μb : Fin d → ℝ)
    {daa dbb dab : ℝ}
    (hdaa : daa = 1 - ∑ k : Fin d, μa k * μa k)
    (hdbb : dbb = 1 - ∑ k : Fin d, μb k * μb k)
    (hdab : dab = 1 - ∑ k : Fin d, μa k * μb k) :
    ¬ (dab < daa ∧ dab < dbb) := by
  rintro ⟨h1, h2⟩
  have hnn := (negative_type_mean_identity μa μb hdaa hdbb hdab).2
  linarith

end NegativeTypeObstruction

section PerronRealization

/-- **Theorem 1(a) (Exact Zero-Mean Centering of Perron Micro-Collision Embedding):**
Whenever unit prototypes `u_α ∈ ℝ^D` satisfy `∑_α v_α u_α = 0` for Perron weights `v_α`,
the mass-rescaled embedding `X_proto(α) = (v_α / (p_α √(1 - b²))) (√(1 - b²) u_α)` has
exact zero `p`-weighted mean for every positive probability vector `p`, with strictly
positive radial scale whenever `v_α > 0`. -/
theorem perron_zero_mean_centering {Q D : ℕ} (p v : Fin Q → ℝ) (u : Fin Q → Fin D → ℝ)
    {b : ℝ} (hp : ∀ α : Fin Q, 0 < p α) (hb : b ^ 2 < 1)
    (hker : ∀ k : Fin D, ∑ α : Fin Q, v α * u α k = 0) :
    let X_proto : Fin Q → Fin D → ℝ := fun α k =>
      (v α / (p α * Real.sqrt (1 - b ^ 2))) * (Real.sqrt (1 - b ^ 2) * u α k)
    (∀ k : Fin D, ∑ α : Fin Q, p α * X_proto α k = 0) ∧
    (∀ α : Fin Q, 0 < v α → 0 < v α / (p α * Real.sqrt (1 - b ^ 2))) := by
  intro X_proto
  have hs_pos : 0 < Real.sqrt (1 - b ^ 2) := Real.sqrt_pos.mpr (by linarith)
  have hs_ne : Real.sqrt (1 - b ^ 2) ≠ 0 := ne_of_gt hs_pos
  constructor
  · intro k
    have hterm : ∀ α : Fin Q, p α * X_proto α k = v α * u α k := by
      intro α
      simp only [X_proto]
      have hp_ne : p α ≠ 0 := ne_of_gt (hp α)
      field_simp [hp_ne, hs_ne]
    simp_rw [hterm]
    exact hker k
  · intro α hv
    exact div_pos hv (mul_pos (hp α) hs_pos)

/-- **Theorem 1(b) (Deterministic Strict Tier Separation):**
Under `2 b² < (1 - b²) min(Δ_min, a_min) / ρ`, every identical-atom collision distance
`b² (1 - m₁)` lies in `[0, 2 b²]`, every distinct-atom distance `1 + (1 - b²) a / ρ - b² m₂`
lies strictly above every collision distance, and distinct tiers separated by `Δ_min` are
strictly ordered for all mark inner products `m₁, m₂ ∈ [-1, 1]`. -/
theorem perron_strict_tier_separation {b2 ρ a_min Δ_min m1 m2 : ℝ}
    (hb0 : 0 < b2) (hb1 : b2 < 1) (hρ : 0 < ρ)
    (hm1 : |m1| ≤ 1) (hm2 : |m2| ≤ 1)
    (hsep_min : 2 * b2 < (1 - b2) * a_min / ρ)
    (hsep_gap : 2 * b2 < (1 - b2) * Δ_min / ρ) :
    let d_col : ℝ → ℝ := fun m => b2 * (1 - m)
    let d_tier : ℝ → ℝ → ℝ := fun a m => 1 + (1 - b2) * a / ρ - b2 * m
    (0 ≤ d_col m1 ∧ d_col m1 ≤ 2 * b2) ∧
    (∀ a : ℝ, a_min ≤ a → d_col m1 < d_tier a m2) ∧
    (∀ a1 a2 : ℝ, a1 + Δ_min ≤ a2 → d_tier a1 m1 < d_tier a2 m2) := by
  intro d_col d_tier
  have hm1_bounds := abs_le.mp hm1
  have hm2_bounds := abs_le.mp hm2
  have hcol_lo : 0 ≤ d_col m1 := by
    simp only [d_col]; nlinarith only [hb0, hm1_bounds.2]
  have hcol_hi : d_col m1 ≤ 2 * b2 := by
    simp only [d_col]; nlinarith only [hb0, hm1_bounds.1]
  refine ⟨⟨hcol_lo, hcol_hi⟩, ?_, ?_⟩
  · intro a ha
    have hfrac : (1 - b2) * a_min / ρ ≤ (1 - b2) * a / ρ := by
      apply div_le_div_of_nonneg_right _ (le_of_lt hρ)
      nlinarith only [hb1, ha]
    have hbm2 : -b2 ≤ -(b2 * m2) := by nlinarith only [hb0, hm2_bounds.2]
    simp only [d_tier]
    linarith only [hcol_hi, hsep_min, hfrac, hbm2, hb1]
  · intro a1 a2 ha12
    have hdiff_a : Δ_min ≤ a2 - a1 := by linarith only [ha12]
    have hfrac : (1 - b2) * Δ_min / ρ ≤ (1 - b2) * (a2 - a1) / ρ := by
      apply div_le_div_of_nonneg_right _ (le_of_lt hρ)
      nlinarith only [hb1, hdiff_a]
    have hdiff_eq : d_tier a2 m2 - d_tier a1 m1 =
        (1 - b2) * (a2 - a1) / ρ + b2 * (m1 - m2) := by
      simp only [d_tier]; ring
    have hmark : -(2 * b2) ≤ b2 * (m1 - m2) := by
      nlinarith only [hb0, hm1_bounds.1, hm2_bounds.2]
    linarith only [hdiff_eq, hfrac, hsep_gap, hmark]

end PerronRealization

section CenteringCutAndMacroCeiling

/-- **Theorem 2(a) (Mass-Free Centering-Cut Nonpositivity):**
If `w > 0` lies in `ker(K)` (`∀ s, ∑_u K_{su} w_u = 0`) and the principal block on `S`
satisfies `w_Sᵀ K_{SS} w_S ≥ 0`, then:
1. `∑_{s ∈ S, u ∉ S} w_s K_{su} w_u = - ∑_{s ∈ S, u ∈ S} w_s K_{su} w_u ≤ 0`,
2. For any nontrivial bipartition `(S, Sᶜ)`, there exists a cross-cut pair `(s, u)` with
   `s ∈ S`, `u ∉ S`, and `K_{su} ≤ 0`, independent of state masses. -/
theorem centering_cut_nonpositivity {T : ℕ} (K : Fin T → Fin T → ℝ) (w : Fin T → ℝ)
    (inS : Fin T → Bool) (hw : ∀ s : Fin T, 0 < w s)
    (hker : ∀ s : Fin T, ∑ u : Fin T, K s u * w u = 0)
    (hpsd_S : 0 ≤ ∑ s : Fin T, ∑ u : Fin T, if (inS s && inS u) then w s * K s u * w u else 0) :
    (∑ s : Fin T, ∑ u : Fin T, if (inS s && !inS u) then w s * K s u * w u else 0) =
      -(∑ s : Fin T, ∑ u : Fin T, if (inS s && inS u) then w s * K s u * w u else 0) ∧
    (∑ s : Fin T, ∑ u : Fin T, if (inS s && !inS u) then w s * K s u * w u else 0) ≤ 0 ∧
    ((∃ s0 : Fin T, inS s0 = true) → (∃ u0 : Fin T, inS u0 = false) →
      ∃ s u : Fin T, inS s = true ∧ inS u = false ∧ K s u ≤ 0) := by
  have hsum_zero :
      (∑ s : Fin T, ∑ u : Fin T, if (inS s && inS u) then w s * K s u * w u else 0) +
      (∑ s : Fin T, ∑ u : Fin T, if (inS s && !inS u) then w s * K s u * w u else 0) = 0 := by
    rw [← Finset.sum_add_distrib]
    have hrow : ∀ s : Fin T,
        (∑ u : Fin T, if (inS s && inS u) then w s * K s u * w u else 0) +
        (∑ u : Fin T, if (inS s && !inS u) then w s * K s u * w u else 0) = 0 := by
      intro s
      rw [← Finset.sum_add_distrib]
      cases hs : inS s
      · simp
      · have hpt : ∀ u : Fin T,
            (if (true && inS u) then w s * K s u * w u else 0) +
            (if (true && !inS u) then w s * K s u * w u else 0) = w s * (K s u * w u) := by
          intro u
          cases hu : inS u <;> simp [mul_assoc]
        simp_rw [hpt, ← Finset.mul_sum, hker s, mul_zero]
    simp_rw [hrow, Finset.sum_const_zero]
  have heq : (∑ s : Fin T, ∑ u : Fin T, if (inS s && !inS u) then w s * K s u * w u else 0) =
      -(∑ s : Fin T, ∑ u : Fin T, if (inS s && inS u) then w s * K s u * w u else 0) := by
    linarith
  have hle : (∑ s : Fin T, ∑ u : Fin T, if (inS s && !inS u) then w s * K s u * w u else 0) ≤ 0 := by
    linarith
  refine ⟨heq, hle, ?_⟩
  rintro ⟨s0, hs0⟩ ⟨u0, hu0⟩
  by_contra hall
  push Not at hall
  have hterm_nn : ∀ s u : Fin T,
      0 ≤ (if (inS s && !inS u) then w s * K s u * w u else 0) := by
    intro s u
    cases hs : inS s <;> cases hu : inS u
    · simp
    · simp
    · simp only [Bool.not_false, Bool.and_self, ↓reduceIte]
      have hKpos : 0 < K s u := hall s u hs hu
      have hws : 0 < w s := hw s
      have hwu : 0 < w u := hw u
      positivity
    · simp
  have hrow_ge : ∀ s : Fin T,
      0 ≤ ∑ u : Fin T, (if (inS s && !inS u) then w s * K s u * w u else 0) :=
    fun s => Finset.sum_nonneg fun u _ => hterm_nn s u
  have hpair_pos : 0 < (if (inS s0 && !inS u0) then w s0 * K s0 u0 * w u0 else 0) := by
    rw [hs0, hu0]
    simp only [Bool.not_false, Bool.and_self, ↓reduceIte]
    have hKpos : 0 < K s0 u0 := hall s0 u0 hs0 hu0
    have hws : 0 < w s0 := hw s0
    have hwu : 0 < w u0 := hw u0
    positivity
  have hinner_ge : (if (inS s0 && !inS u0) then w s0 * K s0 u0 * w u0 else 0) ≤
      ∑ u : Fin T, (if (inS s0 && !inS u) then w s0 * K s0 u * w u else 0) :=
    Finset.single_le_sum (fun u _ => hterm_nn s0 u) (Finset.mem_univ u0)
  have houter_ge : (∑ u : Fin T, (if (inS s0 && !inS u) then w s0 * K s0 u * w u else 0)) ≤
      ∑ s : Fin T, ∑ u : Fin T, (if (inS s && !inS u) then w s * K s u * w u else 0) :=
    Finset.single_le_sum (fun s _ => hrow_ge s) (Finset.mem_univ s0)
  linarith

/-- **Theorem 2(b) (Weak Duality Diagonal-Cap Certificate Principle, eq. (5)):**
Any nonnegative multiplier vector `λ` and shift `δ ≥ 0` certifying `⟨S(λ) + δ I_T, K⟩ ≥ 0`
yields `K_{ss} ≤ ∑_j λ_j b_j + T δ` for every feasible `K` with `tr(K) ≤ T`. -/
theorem dual_sdp_diagonal_cap {T m : ℕ} {inner_SK K_ss tr_K δ : ℝ}
    (lam lhs rhs : Fin m → ℝ)
    (hinner : 0 ≤ inner_SK) (htr : tr_K ≤ (T : ℝ)) (hδ : 0 ≤ δ)
    (hlam : ∀ j : Fin m, 0 ≤ lam j) (hfeas : ∀ j : Fin m, lhs j ≤ rhs j)
    (hid : inner_SK = (∑ j : Fin m, lam j * lhs j) - K_ss + δ * tr_K) :
    K_ss ≤ (∑ j : Fin m, lam j * rhs j) + (T : ℝ) * δ := by
  have hsum : ∑ j : Fin m, lam j * lhs j ≤ ∑ j : Fin m, lam j * rhs j :=
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hfeas j) (hlam j)
  have htr_mul : δ * tr_K ≤ (T : ℝ) * δ := by
    have := mul_le_mul_of_nonneg_left htr hδ
    linarith
  linarith

/-- **Theorem 2(c) (Mass-Free, Isotropy-Free Macro-Energy Ceiling, eq. (6)):**
If `K_{ss} = B_{ss} / (B_{ss} + u_s) ≤ a` (`0 < a < 1`) holds for every state `s ∈ [T]`,
then `u_s ≥ (a⁻¹ - 1) B_{ss}` for all `s` and `β_mac = (∑ B_{ss}) / (∑ (B_{ss} + u_s)) ≤ a`. -/
theorem macro_energy_ceiling {T : ℕ} (B_diag u : Fin T → ℝ) {a : ℝ}
    (ha0 : 0 < a) (_ha1 : a < 1)
    (hd_pos : ∀ s : Fin T, 0 < B_diag s + u s)
    (hcap : ∀ s : Fin T, B_diag s / (B_diag s + u s) ≤ a)
    (htot_pos : 0 < ∑ s : Fin T, (B_diag s + u s)) :
    (∀ s : Fin T, (1 / a - 1) * B_diag s ≤ u s) ∧
    (∑ s : Fin T, B_diag s) / (∑ s : Fin T, (B_diag s + u s)) ≤ a := by
  have ha_ne : a ≠ 0 := ne_of_gt ha0
  have hB_le : ∀ s : Fin T, B_diag s ≤ a * (B_diag s + u s) := by
    intro s
    exact (div_le_iff₀ (hd_pos s)).mp (hcap s)
  have hu_ge : ∀ s : Fin T, (1 / a - 1) * B_diag s ≤ u s := by
    intro s
    have h1 := hB_le s
    have hmul : (1 / a) * B_diag s ≤ B_diag s + u s := by
      have := mul_le_mul_of_nonneg_left h1 (le_of_lt (one_div_pos.mpr ha0))
      have hrhs : (1 / a) * (a * (B_diag s + u s)) = B_diag s + u s := by
        field_simp [ha_ne]
      linarith
    linarith
  refine ⟨hu_ge, ?_⟩
  rw [div_le_iff₀ htot_pos]
  calc ∑ s : Fin T, B_diag s
      ≤ ∑ s : Fin T, a * (B_diag s + u s) := Finset.sum_le_sum fun s _ => hB_le s
    _ = a * ∑ s : Fin T, (B_diag s + u s) := (Finset.mul_sum _ _ _).symm

/-- **Theorem 2(c) Helper (Centered Factor Diagonal Bound):**
For any factor matrix `f : Fin T → Fin r → ℝ` satisfying `∑_s √p_s f_{s,k} = 0` with
positive masses `∑_s p_s = 1`, every state `s₀` satisfies
`B_{s₀,s₀} ≤ (1 - p_{s₀}) tr(B)` where `B_{ss} = ∑_k f_{s,k}²`. -/
theorem single_uncapped_diagonal_bound {T r : ℕ} (f : Fin T → Fin r → ℝ) (p : Fin T → ℝ)
    (hp_pos : ∀ s : Fin T, 0 < p s) (hp_sum : ∑ s : Fin T, p s = 1)
    (hcent : ∀ k : Fin r, ∑ s : Fin T, Real.sqrt (p s) * f s k = 0) (s0 : Fin T) :
    let B_diag : Fin T → ℝ := fun s => ∑ k : Fin r, (f s k) ^ 2
    B_diag s0 ≤ (1 - p s0) * ∑ s : Fin T, B_diag s := by
  intro B_diag
  have hp_erase : ∑ s ∈ Finset.univ.erase s0, p s = 1 - p s0 := by
    have h := Finset.add_sum_erase Finset.univ p (Finset.mem_univ s0)
    linarith
  have hB_erase : ∑ s ∈ Finset.univ.erase s0, B_diag s = (∑ s : Fin T, B_diag s) - B_diag s0 := by
    have h := Finset.add_sum_erase Finset.univ B_diag (Finset.mem_univ s0)
    linarith
  have hk_bound : ∀ k : Fin r,
      p s0 * (f s0 k) ^ 2 ≤ (1 - p s0) * ∑ s ∈ Finset.univ.erase s0, (f s k) ^ 2 := by
    intro k
    have hsplit := Finset.add_sum_erase Finset.univ (fun s => Real.sqrt (p s) * f s k) (Finset.mem_univ s0)
    have hneg : Real.sqrt (p s0) * f s0 k =
        -(∑ s ∈ Finset.univ.erase s0, Real.sqrt (p s) * f s k) := by
      linarith [hcent k]
    have hsq_eq : p s0 * (f s0 k) ^ 2 =
        (∑ s ∈ Finset.univ.erase s0, Real.sqrt (p s) * f s k) ^ 2 := by
      have h1 : (Real.sqrt (p s0) * f s0 k) ^ 2 = p s0 * (f s0 k) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (le_of_lt (hp_pos s0))]
      rw [← h1, hneg, neg_sq]
    rw [hsq_eq]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ.erase s0)
      (fun s => Real.sqrt (p s)) (fun s => f s k)
    have hsp : ∑ s ∈ Finset.univ.erase s0, (Real.sqrt (p s)) ^ 2 = 1 - p s0 := by
      have : ∀ s ∈ Finset.univ.erase s0, (Real.sqrt (p s)) ^ 2 = p s :=
        fun s _ => Real.sq_sqrt (le_of_lt (hp_pos s))
      rw [Finset.sum_congr rfl this, hp_erase]
    rw [hsp] at hcs
    exact hcs
  have hsum_k : p s0 * B_diag s0 ≤ (1 - p s0) * ((∑ s : Fin T, B_diag s) - B_diag s0) := by
    calc p s0 * B_diag s0
        = ∑ k : Fin r, p s0 * (f s0 k) ^ 2 := Finset.mul_sum _ _ _
      _ ≤ ∑ k : Fin r, (1 - p s0) * ∑ s ∈ Finset.univ.erase s0, (f s k) ^ 2 :=
            Finset.sum_le_sum fun k _ => hk_bound k
      _ = (1 - p s0) * ∑ k : Fin r, ∑ s ∈ Finset.univ.erase s0, (f s k) ^ 2 :=
            (Finset.mul_sum _ _ _).symm
      _ = (1 - p s0) * ∑ s ∈ Finset.univ.erase s0, B_diag s := by
            congr 1; exact Finset.sum_comm
      _ = (1 - p s0) * ((∑ s : Fin T, B_diag s) - B_diag s0) := by rw [hB_erase]
  linarith

/-- **Theorem 2(c) (Single-Uncapped State Macro-Energy Ceiling):**
When all states except `s₀` satisfy `K_{ss} ≤ a < 1` and `u_{s₀} ≥ 0`,
`β_mac ≤ [1 + (a⁻¹ - 1) p_{s₀}]⁻¹`. -/
theorem single_uncapped_macro_energy_ceiling {T r : ℕ} (f : Fin T → Fin r → ℝ)
    (p u : Fin T → ℝ) {a : ℝ} (s0 : Fin T)
    (ha0 : 0 < a) (ha1 : a < 1)
    (hp_pos : ∀ s : Fin T, 0 < p s) (hp_sum : ∑ s : Fin T, p s = 1)
    (hcent : ∀ k : Fin r, ∑ s : Fin T, Real.sqrt (p s) * f s k = 0)
    (hu0 : 0 ≤ u s0)
    (hd_pos : ∀ s : Fin T, s ≠ s0 → 0 < (∑ k : Fin r, (f s k) ^ 2) + u s)
    (hcap : ∀ s : Fin T, s ≠ s0 → (∑ k : Fin r, (f s k) ^ 2) / ((∑ k : Fin r, (f s k) ^ 2) + u s) ≤ a)
    (htot_pos : 0 < ∑ s : Fin T, ((∑ k : Fin r, (f s k) ^ 2) + u s)) :
    let B_diag : Fin T → ℝ := fun s => ∑ k : Fin r, (f s k) ^ 2
    (∑ s : Fin T, B_diag s) / (∑ s : Fin T, (B_diag s + u s)) ≤
      1 / (1 + (1 / a - 1) * p s0) := by
  intro B_diag
  have ha_ne : a ≠ 0 := ne_of_gt ha0
  have h1a_pos : 0 < 1 / a - 1 := by
    have h1 : 1 < 1 / a := (one_lt_div ha0).mpr ha1
    linarith
  have hden_pos : 0 < 1 + (1 / a - 1) * p s0 := by
    have := mul_pos h1a_pos (hp_pos s0)
    linarith
  have hBs0 := single_uncapped_diagonal_bound f p hp_pos hp_sum hcent s0
  have hB_other : p s0 * ∑ s : Fin T, B_diag s ≤ ∑ s ∈ Finset.univ.erase s0, B_diag s := by
    have h := Finset.add_sum_erase Finset.univ B_diag (Finset.mem_univ s0)
    linarith
  have hu_other : ∀ s ∈ Finset.univ.erase s0, (1 / a - 1) * B_diag s ≤ u s := by
    intro s hs
    have hne : s ≠ s0 := (Finset.mem_erase.mp hs).1
    have hB_le : B_diag s ≤ a * (B_diag s + u s) :=
      (div_le_iff₀ (hd_pos s hne)).mp (hcap s hne)
    have hmul : (1 / a) * B_diag s ≤ B_diag s + u s := by
      have := mul_le_mul_of_nonneg_left hB_le (le_of_lt (one_div_pos.mpr ha0))
      have hrhs : (1 / a) * (a * (B_diag s + u s)) = B_diag s + u s := by field_simp [ha_ne]
      linarith
    linarith
  have hu_sum : (1 / a - 1) * p s0 * ∑ s : Fin T, B_diag s ≤ ∑ s : Fin T, u s := by
    have h1 : (1 / a - 1) * (p s0 * ∑ s : Fin T, B_diag s) ≤
        (1 / a - 1) * ∑ s ∈ Finset.univ.erase s0, B_diag s :=
      mul_le_mul_of_nonneg_left hB_other (le_of_lt h1a_pos)
    have h2 : (1 / a - 1) * ∑ s ∈ Finset.univ.erase s0, B_diag s ≤
        ∑ s ∈ Finset.univ.erase s0, u s := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum hu_other
    have h3 : ∑ s ∈ Finset.univ.erase s0, u s ≤ ∑ s : Fin T, u s := by
      have h := Finset.add_sum_erase Finset.univ u (Finset.mem_univ s0)
      linarith
    linarith
  have htot_ge : (1 + (1 / a - 1) * p s0) * ∑ s : Fin T, B_diag s ≤
      ∑ s : Fin T, (B_diag s + u s) := by
    rw [Finset.sum_add_distrib]
    linarith
  rw [div_le_div_iff₀ htot_pos hden_pos]
  linarith

end CenteringCutAndMacroCeiling

section IsoSpectralCopula

/-- **Theorem 3(a, b) (Iso-Spectral Copula Marginal Invariance & Simultaneous Collision Probability):**
For `R ≥ 1` micro-prototypes and coupling `θ ∈ ℝ`, the joint prototype law
`J(a, b) = θ · 𝟙{a = b}/R + (1 - θ)/R²` has exact uniform marginals `1/R` independent of `θ`
and exact simultaneous collision probability `∑_{a,b} J(a, b)² = (1 + (R - 1) θ²) / R²`. -/
theorem copula_marginal_invariance {R : ℕ} (hR : 1 ≤ R) (θ : ℝ) :
    let J : Fin R → Fin R → ℝ := fun a b =>
      θ * (if a = b then 1 / (R : ℝ) else 0) + (1 - θ) / (R : ℝ) ^ 2
    (∀ a : Fin R, ∑ b : Fin R, J a b = 1 / (R : ℝ)) ∧
    (∀ b : Fin R, ∑ a : Fin R, J a b = 1 / (R : ℝ)) ∧
    (∑ a : Fin R, ∑ b : Fin R, (J a b) ^ 2 = (1 + ((R : ℝ) - 1) * θ ^ 2) / (R : ℝ) ^ 2) := by
  intro J
  have hR_pos : (0 : ℝ) < (R : ℝ) := by exact_mod_cast hR
  have hR_ne : (R : ℝ) ≠ 0 := ne_of_gt hR_pos
  have hrow : ∀ a : Fin R, ∑ b : Fin R, J a b = 1 / (R : ℝ) := by
    intro a
    simp only [J, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp [hR_ne]
    ring
  have hcol : ∀ b : Fin R, ∑ a : Fin R, J a b = 1 / (R : ℝ) := by
    intro b
    simp only [J, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp [hR_ne]
    ring
  refine ⟨hrow, hcol, ?_⟩
  have hterm : ∀ a b : Fin R, (J a b) ^ 2 =
      (if a = b then (θ / (R : ℝ) + (1 - θ) / (R : ℝ) ^ 2) ^ 2 - ((1 - θ) / (R : ℝ) ^ 2) ^ 2 else 0) +
      ((1 - θ) / (R : ℝ) ^ 2) ^ 2 := by
    intro a b
    simp only [J]
    by_cases hab : a = b
    · simp only [hab, ↓reduceIte]; ring
    · simp only [hab, ↓reduceIte]; ring
  simp_rw [hterm]
  simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hR_ne]
  ring

/-- **Theorem 3(c) (Degree-4 Efron–Stein Monotonicity Sandwich & Bias Inequality, eqs. (9)–(10)):**
For `β ∈ [0, 1]` and nonnegative Efron–Stein components `A₂, A₃, A₄ ≥ 0` summing to `T_n`,
`F(β) = F₀ + A₂ β² + A₃ β³ + A₄ β⁴` obeys `F₀ + β⁴ T_n ≤ F(β) ≤ F₀ + β² T_n` and
`F(β) - (P₁₁ - (1 - β²) T_∞) ≤ (F(1) - P₁₁) - (1 - β²)(T_n - T_∞)`. -/
theorem efron_stein_degree4_sandwich {F0 A2 A3 A4 T_n P11 T_inf β : ℝ}
    (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hA2 : 0 ≤ A2) (hA3 : 0 ≤ A3) (hA4 : 0 ≤ A4)
    (hsum : A2 + A3 + A4 = T_n) :
    let F : ℝ → ℝ := fun b => F0 + A2 * b ^ 2 + A3 * b ^ 3 + A4 * b ^ 4
    (F0 + β ^ 4 * T_n ≤ F β ∧ F β ≤ F0 + β ^ 2 * T_n) ∧
    (F β - (P11 - (1 - β ^ 2) * T_inf) ≤ (F 1 - P11) - (1 - β ^ 2) * (T_n - T_inf)) := by
  intro F
  have hβ2_nn : 0 ≤ β ^ 2 := sq_nonneg β
  have h4le3 : β ^ 4 ≤ β ^ 3 := by
    have : β ^ 3 - β ^ 4 = β ^ 3 * (1 - β) := by ring
    have hnn : 0 ≤ β ^ 3 * (1 - β) := mul_nonneg (pow_nonneg hβ0 3) (by linarith)
    linarith
  have h3le2 : β ^ 3 ≤ β ^ 2 := by
    have : β ^ 2 - β ^ 3 = β ^ 2 * (1 - β) := by ring
    have hnn : 0 ≤ β ^ 2 * (1 - β) := mul_nonneg hβ2_nn (by linarith)
    linarith
  have h4le2 : β ^ 4 ≤ β ^ 2 := le_trans h4le3 h3le2
  have hlo : F0 + β ^ 4 * T_n ≤ F β := by
    simp only [F]; rw [← hsum]
    have t2 : A2 * β ^ 4 ≤ A2 * β ^ 2 := mul_le_mul_of_nonneg_left h4le2 hA2
    have t3 : A3 * β ^ 4 ≤ A3 * β ^ 3 := mul_le_mul_of_nonneg_left h4le3 hA3
    linarith
  have hhi : F β ≤ F0 + β ^ 2 * T_n := by
    simp only [F]; rw [← hsum]
    have t3 : A3 * β ^ 3 ≤ A3 * β ^ 2 := mul_le_mul_of_nonneg_left h3le2 hA3
    have t4 : A4 * β ^ 4 ≤ A4 * β ^ 2 := mul_le_mul_of_nonneg_left h4le2 hA4
    linarith
  have hF1 : F 1 = F0 + T_n := by
    simp only [F]; rw [← hsum]; ring
  refine ⟨⟨hlo, hhi⟩, ?_⟩
  rw [hF1]
  linarith

/-- **Theorem 3(d) (Radial Cross-Prediction `R²` Attenuation & Pathwise Cosine Invariance):**
For independent symmetric sign scaling `A = 1 + a ε` (`ε ∈ {-1, 1}`, `|a| < 1`):
1. `𝔼[A] = 1` and `𝔼[A²] = 1 + a²`,
2. `A > 0` pathwise, preserving unit-normalized direction `(A x_k) / (A ‖x‖) = x_k / ‖x‖`,
3. Optimal linear variance-weighted cross-prediction `R²` divides by `(1 + a_X²)(1 + a_Y²)`. -/
theorem radial_r2_attenuation {aX aY ε xk norm_x num trY : ℝ}
    (haX : |aX| < 1) (hε : ε = 1 ∨ ε = -1) (hnorm : norm_x ≠ 0) (htrY : trY ≠ 0) :
    ((1 / 2 : ℝ) * ((1 + aX) + (1 - aX)) = 1) ∧
    ((1 / 2 : ℝ) * ((1 + aX) ^ 2 + (1 - aX) ^ 2) = 1 + aX ^ 2) ∧
    (0 < 1 + aX * ε) ∧
    (((1 + aX * ε) * xk) / ((1 + aX * ε) * norm_x) = xk / norm_x) ∧
    ((num / (1 + aX ^ 2)) / ((1 + aY ^ 2) * trY) =
      (num / trY) / ((1 + aX ^ 2) * (1 + aY ^ 2))) := by
  have haX_bounds := abs_lt.mp haX
  have hA_pos : 0 < 1 + aX * ε := by
    rcases hε with rfl | rfl <;> linarith
  have hA_ne : 1 + aX * ε ≠ 0 := ne_of_gt hA_pos
  have hX_ne : 1 + aX ^ 2 ≠ 0 := by positivity
  have hY_ne : 1 + aY ^ 2 ≠ 0 := by positivity
  refine ⟨by ring, by ring, hA_pos, ?_, ?_⟩
  · field_simp [hA_ne, hnorm]
  · field_simp [hX_ne, hY_ne, htrY]

end IsoSpectralCopula

end

end GenesisFormal.OrdinalCosine

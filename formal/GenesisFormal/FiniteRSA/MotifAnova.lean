import GenesisFormal.FiniteRSA.SpectralHubness
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Nat.Choose.Basic

/-!
# Exact 9-Motif Expansion, Motif-ANOVA Conservation Law, and Vertex-Channel Envelope (Finite-Sample RSA)

Formalizes the universal algebraic core of the Finite-Sample RSA manuscript (Sections 2–3)
(Propositions 1–2 and Theorem 1):

1. **Deterministic tie-deficit bound (Proposition 1):**
   `|r_n - r_0| ≤ δ_X + δ_Y` for arbitrary `|r_n| ≤ 1` and `δ_X, δ_Y ∈ [0, 1]`.
2. **Exact 9-motif partition completeness and explicit `O(n⁻²)` remainder (Proposition 2):**
   For every `n ≥ 6`, `∑_{k=1}^9 N_k(n) = (C(n, 2) - 1)²` (proved over both `ℕ` and `ℝ`),
   with exact rational motif-weight identities and explicit universal non-asymptotic
   error bound `≤ 492 / n²` for `|ψ_k| ≤ 3`.
3. **Motif-ANOVA decomposition, cyclic identity, conservation law, and two-sided
   vertex-channel envelope (Theorem 1):**
   - Exact 3-edge cyclic sign identity on any three distinct reals (giving `2 A_SS + B_SS = 3`),
   - Complete finite-support Hoeffding–ANOVA orthogonality on `Fin S` (`E_S = 2‖g_S‖² + ‖φ_S‖²`,
     `P = 6κ_g + 3κ_φ`, `A = P - 3κ_g + V`, `B = P + 3κ_g + 3Z`),
   - Exact conservation law `Φ + B = 4P + 3Z` (`Φ := 3P - 3κ_g`),
   - Cross-source bound `|B - P| ≤ 2 √((1 - A_XX)(1 - A_YY))`,
   - Universal two-sided vertex-channel envelope
     `(11P - 1)/4 ≤ (11P - 3√(E_X E_Y))/4 ≤ Φ ≤ (11P + 3√(E_X E_Y))/4 ≤ (11P + 1)/4`.
-/

namespace GenesisFormal.FiniteRSA

open scoped BigOperators

noncomputable section

section TieDeficitBound

/-- **Proposition 1 (Deterministic Tie-Deficit Bound):**
For any tie-corrected Spearman correlation `r_n ∈ [-1, 1]` and tie-deficit fractions
`δ_X, δ_Y ∈ [0, 1]`, the fixed-denominator surrogate `r_0 = r_n √((1 - δ_X)(1 - δ_Y))`
satisfies `|r_n - r_0| ≤ δ_X + δ_Y`. -/
theorem tie_deficit_bound {r_n δX δY : ℝ} (hr : |r_n| ≤ 1)
    (hX0 : 0 ≤ δX) (hX1 : δX ≤ 1) (hY0 : 0 ≤ δY) (hY1 : δY ≤ 1) :
    let r_0 : ℝ := r_n * Real.sqrt ((1 - δX) * (1 - δY))
    |r_n - r_0| ≤ δX + δY := by
  intro r_0
  have hprod_le : (1 - δX) * (1 - δY) ≤ 1 := by nlinarith
  have hsqrt_le : Real.sqrt ((1 - δX) * (1 - δY)) ≤ 1 := by
    calc Real.sqrt ((1 - δX) * (1 - δY))
        ≤ Real.sqrt 1 := Real.sqrt_le_sqrt hprod_le
      _ = 1 := Real.sqrt_one
  have hfactor : r_n - r_0 = r_n * (1 - Real.sqrt ((1 - δX) * (1 - δY))) := by
    simp only [r_0]; ring
  have h1s_abs : |1 - Real.sqrt ((1 - δX) * (1 - δY))| =
      1 - Real.sqrt ((1 - δX) * (1 - δY)) := abs_of_nonneg (by linarith)
  rw [hfactor, abs_mul, h1s_abs]
  calc |r_n| * (1 - Real.sqrt ((1 - δX) * (1 - δY)))
      ≤ 1 * (1 - Real.sqrt ((1 - δX) * (1 - δY))) := by
          gcongr; linarith
    _ = 1 - Real.sqrt ((1 - δX) * (1 - δY)) := one_mul _
    _ ≤ δX + δY := one_sub_sqrt_mul_le hX0 hX1 hY0 hY1

end TieDeficitBound

section NineMotifExpansion

/-- Exact real-valued motif counts `N₁, ..., N₉` from Table 1 of the Finite-Sample RSA manuscript. -/
def motifN1 (n : ℝ) : ℝ := ((n - 2) * (n - 3) / 2) * ((n - 4) * (n - 5) / 2)
def motifN2 (n : ℝ) : ℝ := 2 * (n - 2) * (n - 3) * (n - 4)
def motifN3 (n : ℝ) : ℝ := (n - 2) * (n - 3) * (n - 4)
def motifN4 (n : ℝ) : ℝ := (n - 2) * (n - 3) / 2
def motifN5 (n : ℝ) : ℝ := 2 * (n - 2)
def motifN6 (n : ℝ) : ℝ := 2 * (n - 2) * (n - 3)
def motifN7 (n : ℝ) : ℝ := 2 * (n - 2) * (n - 3)
def motifN8 (n : ℝ) : ℝ := 2 * (n - 2)
def motifN9 (n : ℝ) : ℝ := 4 * (n - 2) * (n - 3)

/-- **Proposition 2 (Exact 9-Motif Partition Completeness over `ℝ`):**
`∑_{k=1}^9 N_k(n) = (M - 1)²` identically for `M = n(n - 1)/2`. -/
theorem nine_motif_sum_eq_real (n : ℝ) :
    let M : ℝ := n * (n - 1) / 2
    motifN1 n + motifN2 n + motifN3 n + motifN4 n + motifN5 n +
      motifN6 n + motifN7 n + motifN8 n + motifN9 n = (M - 1) ^ 2 := by
  simp only [motifN1, motifN2, motifN3, motifN4, motifN5, motifN6, motifN7, motifN8, motifN9]
  ring

/-- **Proposition 2 (Exact 9-Motif Partition Completeness over `ℕ`):**
For every `n ≥ 6`, the nine combinatorial `Nat.choose` / product counts in Table 1
sum identically to `(n.choose 2 - 1)²`. -/
theorem nine_motif_sum_nat {n : ℕ} (hn : 6 ≤ n) :
    (n - 2).choose 2 * (n - 4).choose 2 +
      2 * (n - 2) * (n - 3) * (n - 4) +
      (n - 2) * (n - 3) * (n - 4) +
      (n - 2).choose 2 +
      2 * (n - 2) +
      2 * (n - 2) * (n - 3) +
      2 * (n - 2) * (n - 3) +
      2 * (n - 2) +
      4 * (n - 2) * (n - 3) = (n.choose 2 - 1) ^ 2 := by
  have hch : ∀ k : ℕ, 2 ≤ k → (k.choose 2 : ℝ) = (k : ℝ) * ((k : ℝ) - 1) / 2 := by
    intro k hk
    rw [Nat.choose_two_right]
    have hdvd : 2 ∣ k * (k - 1) := Nat.even_mul_pred_self k |>.two_dvd
    rw [Nat.cast_div hdvd (by norm_num)]
    have hk1 : ((k - 1 : ℕ) : ℝ) = (k : ℝ) - 1 := by
      rw [Nat.cast_sub (by omega : 1 ≤ k)]; norm_num
    push_cast
    rw [hk1]
  have hMge1 : 1 ≤ n.choose 2 := by
    have h6 : (6 : ℕ).choose 2 ≤ n.choose 2 := Nat.choose_le_choose 2 hn
    have h6c : (6 : ℕ).choose 2 = 15 := by decide
    omega
  -- Cast both sides to ℝ and invoke `nine_motif_sum_eq_real`
  have hcast : ((
      (n - 2).choose 2 * (n - 4).choose 2 +
      2 * (n - 2) * (n - 3) * (n - 4) +
      (n - 2) * (n - 3) * (n - 4) +
      (n - 2).choose 2 +
      2 * (n - 2) +
      2 * (n - 2) * (n - 3) +
      2 * (n - 2) * (n - 3) +
      2 * (n - 2) +
      4 * (n - 2) * (n - 3) : ℕ) : ℝ) = (((n.choose 2 - 1) ^ 2 : ℕ) : ℝ) := by
    push_cast [hMge1]
    rw [hch (n - 2) (by omega), hch (n - 4) (by omega), hch n (by omega)]
    have hn2 : ((n - 2 : ℕ) : ℝ) = (n : ℝ) - 2 := by rw [Nat.cast_sub (by omega)]; norm_num
    have hn3 : ((n - 3 : ℕ) : ℝ) = (n : ℝ) - 3 := by rw [Nat.cast_sub (by omega)]; norm_num
    have hn4 : ((n - 4 : ℕ) : ℝ) = (n : ℝ) - 4 := by rw [Nat.cast_sub (by omega)]; norm_num
    rw [hn2, hn3, hn4]
    have hreal := nine_motif_sum_eq_real (n : ℝ)
    simp only [motifN1, motifN2, motifN3, motifN4, motifN5, motifN6, motifN7, motifN8, motifN9] at hreal
    linarith
  exact_mod_cast hcast

/-- **Proposition 2 (Exact Rational Motif-Weight Reductions & Universal `O(n⁻²)` Remainder Bound):**
For every `n ≥ 6` and any motif expectations `ψ₁, ..., ψ₉ ∈ [-3, 3]` (with `P = ψ₁, A = ψ₂, B = ψ₃`),
the exact 9-motif expectation satisfies the explicit universal bound
`|((∑_{k=1}^9 N_k ψ_k) / (M² - 1)) - (P + 4(2A + B - 3P)/n)| ≤ 492 / n²`. -/
theorem nine_motif_leading_expansion_bound {n : ℝ} (hn : 6 ≤ n)
    {P A B ψ4 ψ5 ψ6 ψ7 ψ8 ψ9 : ℝ}
    (hP : |P| ≤ 3) (hA : |A| ≤ 3) (hB : |B| ≤ 3)
    (h4 : |ψ4| ≤ 3) (h5 : |ψ5| ≤ 3) (h6 : |ψ6| ≤ 3)
    (h7 : |ψ7| ≤ 3) (h8 : |ψ8| ≤ 3) (h9 : |ψ9| ≤ 3) :
    let M : ℝ := n * (n - 1) / 2
    let exact := (motifN1 n * P + motifN2 n * A + motifN3 n * B +
      motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
      motifN7 n * ψ7 + motifN8 n * ψ8 + motifN9 n * ψ9) / (M ^ 2 - 1)
    |exact - (P + 4 * (2 * A + B - 3 * P) / n)| ≤ 492 / n ^ 2 := by
  intro M exact
  have hn_pos : 0 < n := by linarith
  have hn_ne : n ≠ 0 := ne_of_gt hn_pos
  have hn2_pos : 0 < n - 2 := by linarith
  have hn2_ne : n - 2 ≠ 0 := ne_of_gt hn2_pos
  have hQ_pos : 0 < n ^ 3 + n + 2 := by positivity
  have hQ_ne : n ^ 3 + n + 2 ≠ 0 := ne_of_gt hQ_pos
  have hM2_eq : M ^ 2 - 1 = (n - 2) * (n ^ 3 + n + 2) / 4 := by
    simp only [M]; ring
  have hM2_pos : 0 < M ^ 2 - 1 := by
    rw [hM2_eq]; positivity
  have hM2_ne : M ^ 2 - 1 ≠ 0 := ne_of_gt hM2_pos
  -- Exact reduced weights after canceling (n - 2)
  have hw1 : motifN1 n / (M ^ 2 - 1) - (1 - 12 / n) =
      (46 * n ^ 2 - 50 * n + 24) / (n * (n ^ 3 + n + 2)) := by
    rw [hM2_eq]; simp only [motifN1]
    field_simp [hn_ne, hn2_ne, hQ_ne]; ring
  have hw2 : motifN2 n / (M ^ 2 - 1) - 8 / n =
      (-56 * n ^ 2 + 88 * n - 16) / (n * (n ^ 3 + n + 2)) := by
    rw [hM2_eq]; simp only [motifN2]
    field_simp [hn_ne, hn2_ne, hQ_ne]; ring
  have hw3 : motifN3 n / (M ^ 2 - 1) - 4 / n =
      (-28 * n ^ 2 + 44 * n - 8) / (n * (n ^ 3 + n + 2)) := by
    rw [hM2_eq]; simp only [motifN3]
    field_simp [hn_ne, hn2_ne, hQ_ne]; ring
  have hw_tail : (motifN4 n + motifN5 n + motifN6 n + motifN7 n + motifN8 n + motifN9 n) / (M ^ 2 - 1) =
      (34 * n - 86) / (n ^ 3 + n + 2) := by
    rw [hM2_eq]
    simp only [motifN4, motifN5, motifN6, motifN7, motifN8, motifN9]
    field_simp [hn2_ne, hQ_ne]; ring
  -- Nonnegativity of tail counts for n ≥ 6
  have hN4 : 0 ≤ motifN4 n := by simp only [motifN4]; nlinarith
  have hN5 : 0 ≤ motifN5 n := by simp only [motifN5]; linarith
  have hN6 : 0 ≤ motifN6 n := by simp only [motifN6]; nlinarith
  have hN7 : 0 ≤ motifN7 n := by simp only [motifN7]; nlinarith
  have hN8 : 0 ≤ motifN8 n := by simp only [motifN8]; linarith
  have hN9 : 0 ≤ motifN9 n := by simp only [motifN9]; nlinarith
  -- Split exact - (P + 4(2A + B - 3P)/n) into 4 terms
  have hdiff : exact - (P + 4 * (2 * A + B - 3 * P) / n) =
      (motifN1 n / (M ^ 2 - 1) - (1 - 12 / n)) * P +
      (motifN2 n / (M ^ 2 - 1) - 8 / n) * A +
      (motifN3 n / (M ^ 2 - 1) - 4 / n) * B +
      (motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
       motifN7 n * ψ7 + motifN8 n * ψ8 + motifN9 n * ψ9) / (M ^ 2 - 1) := by
    simp only [exact]
    field_simp [hn_ne, hM2_ne]
    ring
  -- Bound each of the 4 error weights by c / n²
  have hden_pos : 0 < n * (n ^ 3 + n + 2) := mul_pos hn_pos hQ_pos
  have hb1 : |motifN1 n / (M ^ 2 - 1) - (1 - 12 / n)| ≤ 46 / n ^ 2 := by
    rw [hw1, abs_div, abs_of_pos hden_pos]
    have hnum_pos : 0 ≤ 46 * n ^ 2 - 50 * n + 24 := by nlinarith only [hn]
    rw [abs_of_nonneg hnum_pos, div_le_div_iff₀ hden_pos (by positivity)]
    have hdiff_pos : 0 ≤ 50 * n ^ 3 + 22 * n ^ 2 + 92 * n := by positivity
    have hpol : 46 * (n * (n ^ 3 + n + 2)) - (46 * n ^ 2 - 50 * n + 24) * n ^ 2 =
      50 * n ^ 3 + 22 * n ^ 2 + 92 * n := by ring
    linarith only [hdiff_pos, hpol]
  have hb2 : |motifN2 n / (M ^ 2 - 1) - 8 / n| ≤ 56 / n ^ 2 := by
    rw [hw2, abs_div, abs_of_pos hden_pos]
    have hnum_neg : -56 * n ^ 2 + 88 * n - 16 ≤ 0 := by nlinarith only [hn]
    rw [abs_of_nonpos hnum_neg, div_le_div_iff₀ hden_pos (by positivity)]
    have hdiff_pos : 0 ≤ 88 * n ^ 3 + 40 * n ^ 2 + 112 * n := by positivity
    have hpol : 56 * (n * (n ^ 3 + n + 2)) - -(-56 * n ^ 2 + 88 * n - 16) * n ^ 2 =
      88 * n ^ 3 + 40 * n ^ 2 + 112 * n := by ring
    linarith only [hdiff_pos, hpol]
  have hb3 : |motifN3 n / (M ^ 2 - 1) - 4 / n| ≤ 28 / n ^ 2 := by
    rw [hw3, abs_div, abs_of_pos hden_pos]
    have hnum_neg : -28 * n ^ 2 + 44 * n - 8 ≤ 0 := by nlinarith only [hn]
    rw [abs_of_nonpos hnum_neg, div_le_div_iff₀ hden_pos (by positivity)]
    have hdiff_pos : 0 ≤ 44 * n ^ 3 + 20 * n ^ 2 + 56 * n := by positivity
    have hpol : 28 * (n * (n ^ 3 + n + 2)) - -(-28 * n ^ 2 + 44 * n - 8) * n ^ 2 =
      44 * n ^ 3 + 20 * n ^ 2 + 56 * n := by ring
    linarith only [hdiff_pos, hpol]
  have htail_abs : |(motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
      motifN7 n * ψ7 + motifN8 n * ψ8 + motifN9 n * ψ9) / (M ^ 2 - 1)| ≤
      3 * ((34 * n - 86) / (n ^ 3 + n + 2)) := by
    rw [abs_div, abs_of_pos hM2_pos, ← hw_tail]
    have htri : |motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
        motifN7 n * ψ7 + motifN8 n * ψ8 + motifN9 n * ψ9| ≤
        3 * (motifN4 n + motifN5 n + motifN6 n + motifN7 n + motifN8 n + motifN9 n) := by
      have ha4 : |motifN4 n * ψ4| ≤ 3 * motifN4 n := by
        rw [abs_mul, abs_of_nonneg hN4]; nlinarith only [h4, hN4]
      have ha5 : |motifN5 n * ψ5| ≤ 3 * motifN5 n := by
        rw [abs_mul, abs_of_nonneg hN5]; nlinarith only [h5, hN5]
      have ha6 : |motifN6 n * ψ6| ≤ 3 * motifN6 n := by
        rw [abs_mul, abs_of_nonneg hN6]; nlinarith only [h6, hN6]
      have ha7 : |motifN7 n * ψ7| ≤ 3 * motifN7 n := by
        rw [abs_mul, abs_of_nonneg hN7]; nlinarith only [h7, hN7]
      have ha8 : |motifN8 n * ψ8| ≤ 3 * motifN8 n := by
        rw [abs_mul, abs_of_nonneg hN8]; nlinarith only [h8, hN8]
      have ha9 : |motifN9 n * ψ9| ≤ 3 * motifN9 n := by
        rw [abs_mul, abs_of_nonneg hN9]; nlinarith only [h9, hN9]
      have t := abs_add_le (motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
        motifN7 n * ψ7 + motifN8 n * ψ8) (motifN9 n * ψ9)
      have t2 := abs_add_le (motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
        motifN7 n * ψ7) (motifN8 n * ψ8)
      have t3 := abs_add_le (motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6) (motifN7 n * ψ7)
      have t4 := abs_add_le (motifN4 n * ψ4 + motifN5 n * ψ5) (motifN6 n * ψ6)
      have t5 := abs_add_le (motifN4 n * ψ4) (motifN5 n * ψ5)
      linarith only [ha4, ha5, ha6, ha7, ha8, ha9, t, t2, t3, t4, t5]
    have hdiv := div_le_div_of_nonneg_right htri (le_of_lt hM2_pos)
    linarith only [hdiv, mul_div_assoc (3 : ℝ) (motifN4 n + motifN5 n + motifN6 n + motifN7 n + motifN8 n + motifN9 n) (M ^ 2 - 1)]
  have hb_tail : 3 * ((34 * n - 86) / (n ^ 3 + n + 2)) ≤ 102 / n ^ 2 := by
    have hle : (34 * n - 86) / (n ^ 3 + n + 2) ≤ 34 / n ^ 2 := by
      rw [div_le_div_iff₀ hQ_pos (by positivity)]
      have hdiff_pos : 0 ≤ 86 * n ^ 2 + 34 * n + 68 := by positivity
      have hpol : 34 * (n ^ 3 + n + 2) - (34 * n - 86) * n ^ 2 =
        86 * n ^ 2 + 34 * n + 68 := by ring
      linarith only [hdiff_pos, hpol]
    have h34 : 3 * (34 / n ^ 2) = 102 / n ^ 2 := by ring
    linarith only [hle, h34]
  -- Combine all 4 bounds via triangle inequality
  rw [hdiff]
  have hm1 : |(motifN1 n / (M ^ 2 - 1) - (1 - 12 / n)) * P| ≤ (46 / n ^ 2) * 3 := by
    rw [abs_mul]; exact mul_le_mul hb1 hP (abs_nonneg P) (by positivity)
  have hm2 : |(motifN2 n / (M ^ 2 - 1) - 8 / n) * A| ≤ (56 / n ^ 2) * 3 := by
    rw [abs_mul]; exact mul_le_mul hb2 hA (abs_nonneg A) (by positivity)
  have hm3 : |(motifN3 n / (M ^ 2 - 1) - 4 / n) * B| ≤ (28 / n ^ 2) * 3 := by
    rw [abs_mul]; exact mul_le_mul hb3 hB (abs_nonneg B) (by positivity)
  have h12 := abs_add_le ((motifN1 n / (M ^ 2 - 1) - (1 - 12 / n)) * P)
    ((motifN2 n / (M ^ 2 - 1) - 8 / n) * A)
  have h123 := abs_add_le ((motifN1 n / (M ^ 2 - 1) - (1 - 12 / n)) * P +
    (motifN2 n / (M ^ 2 - 1) - 8 / n) * A) ((motifN3 n / (M ^ 2 - 1) - 4 / n) * B)
  have h1234 := abs_add_le (((motifN1 n / (M ^ 2 - 1) - (1 - 12 / n)) * P +
    (motifN2 n / (M ^ 2 - 1) - 8 / n) * A) + (motifN3 n / (M ^ 2 - 1) - 4 / n) * B)
    ((motifN4 n * ψ4 + motifN5 n * ψ5 + motifN6 n * ψ6 +
      motifN7 n * ψ7 + motifN8 n * ψ8 + motifN9 n * ψ9) / (M ^ 2 - 1))
  have h492 : (46 / n ^ 2) * 3 + (56 / n ^ 2) * 3 + (28 / n ^ 2) * 3 + 102 / n ^ 2 = 492 / n ^ 2 := by ring
  linarith only [hm1, hm2, hm3, htail_abs, hb_tail, h12, h123, h1234, h492]

end NineMotifExpansion

section MotifAnovaCore

/-- Real sign function `sign(x) ∈ {-1, 0, +1}`. -/
def signReal (x : ℝ) : ℝ :=
  if 0 < x then 1 else if x < 0 then -1 else 0

lemma signReal_pos {x : ℝ} (hx : 0 < x) : signReal x = 1 := if_pos hx

lemma signReal_neg {x : ℝ} (hx : x < 0) : signReal x = -1 := by
  unfold signReal
  rw [if_neg (not_lt.mpr (le_of_lt hx)), if_pos hx]

/-- **Theorem 1(b) Deterministic Core (3-Edge Cyclic Sign Identity):**
For any three pairwise distinct real dissimilarities `d₁, d₂, d₃`,
`sign(d₁ - d₂) sign(d₁ - d₃) + sign(d₂ - d₁) sign(d₂ - d₃) + sign(d₃ - d₁) sign(d₃ - d₂) = 1`.
Taking expectations and multiplying by 3 yields `2 A_SS + B_SS = 3`. -/
theorem cyclic_sign_identity_distinct {d1 d2 d3 : ℝ}
    (h12 : d1 ≠ d2) (h13 : d1 ≠ d3) (h23 : d2 ≠ d3) :
    signReal (d1 - d2) * signReal (d1 - d3) +
    signReal (d2 - d1) * signReal (d2 - d3) +
    signReal (d3 - d1) * signReal (d3 - d2) = 1 := by
  rcases lt_or_gt_of_ne h12 with h12lt | h12gt <;>
  rcases lt_or_gt_of_ne h13 with h13lt | h13gt <;>
  rcases lt_or_gt_of_ne h23 with h23lt | h23gt
  · rw [signReal_neg (by linarith), signReal_neg (by linarith),
        signReal_pos (by linarith), signReal_neg (by linarith),
        signReal_pos (by linarith), signReal_pos (by linarith)]; ring
  · rw [signReal_neg (by linarith), signReal_neg (by linarith),
        signReal_pos (by linarith), signReal_pos (by linarith),
        signReal_pos (by linarith), signReal_neg (by linarith)]; ring
  · exfalso; linarith
  · rw [signReal_neg (by linarith), signReal_pos (by linarith),
        signReal_pos (by linarith), signReal_pos (by linarith),
        signReal_neg (by linarith), signReal_neg (by linarith)]; ring
  · rw [signReal_pos (by linarith), signReal_neg (by linarith),
        signReal_neg (by linarith), signReal_neg (by linarith),
        signReal_pos (by linarith), signReal_pos (by linarith)]; ring
  · exfalso; linarith
  · rw [signReal_pos (by linarith), signReal_pos (by linarith),
        signReal_neg (by linarith), signReal_neg (by linarith),
        signReal_neg (by linarith), signReal_pos (by linarith)]; ring
  · rw [signReal_pos (by linarith), signReal_pos (by linarith),
        signReal_neg (by linarith), signReal_pos (by linarith),
        signReal_neg (by linarith), signReal_neg (by linarith)]; ring

/-- **Theorem 1(b) Cross-Source Bound:**
Whenever `|B - P| ≤ 3 √(E_DX E_DY)` with `3 E_DX = 2(1 - A_XX)` and `3 E_DY = 2(1 - A_YY)`,
`|B - P| ≤ 2 √((1 - A_XX)(1 - A_YY))`. -/
theorem cross_source_B_sub_P_bound {B P EDX EDY AXX AYY : ℝ}
    (hcs : |B - P| ≤ 3 * Real.sqrt (EDX * EDY))
    (hX : 3 * EDX = 2 * (1 - AXX)) (hY : 3 * EDY = 2 * (1 - AYY)) :
    |B - P| ≤ 2 * Real.sqrt ((1 - AXX) * (1 - AYY)) := by
  have hprod : EDX * EDY = (4 / 9 : ℝ) * ((1 - AXX) * (1 - AYY)) := by
    have hmul : (3 * EDX) * (3 * EDY) = (2 * (1 - AXX)) * (2 * (1 - AYY)) := by rw [hX, hY]
    linarith
  have hsqrt : Real.sqrt (EDX * EDY) = (2 / 3 : ℝ) * Real.sqrt ((1 - AXX) * (1 - AYY)) := by
    rw [hprod, Real.sqrt_mul (by positivity)]
    have h49 : Real.sqrt (4 / 9 : ℝ) = 2 / 3 := by
      rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2 / 3)]
      norm_num
    rw [h49]
  linarith

/-- **Theorem 1(c) (Exact Conservation Law):**
For `Φ := 3P - 3κ_g` and `B = P + 3κ_g + 3Z`, the hubness covariance `κ_g` cancels
identically: `Φ + B = 4P + 3Z`. -/
theorem motif_conservation_law {P B κ_g Z : ℝ} (hB : B = P + 3 * κ_g + 3 * Z) :
    let Φ : ℝ := 3 * P - 3 * κ_g
    Φ + B = 4 * P + 3 * Z := by
  intro Φ
  simp only [Φ]
  linarith

/-- **Theorem 1(a, d) (Universal Two-Sided Vertex-Channel Envelope, eqs. (10)–(11)):**
From the orthogonal energy decomposition `P = 6κ_g + 3κ_φ`, `E_X = 2 g_X² + φ_X² ≤ 1/3`,
`E_Y = 2 g_Y² + φ_Y² ≤ 1/3`, and Cauchy–Schwarz bounds `|κ_g| ≤ g_X g_Y`, `|κ_φ| ≤ φ_X φ_Y`:
1. `|P - 12 κ_g| ≤ 6 g_X g_Y + 3 φ_X φ_Y ≤ 3 √(E_X E_Y) ≤ 1`,
2. `(11P - 1)/4 ≤ (11P - 3√(E_X E_Y))/4 ≤ Φ ≤ (11P + 3√(E_X E_Y))/4 ≤ (11P + 1)/4`
   where `Φ := 3P - 3κ_g`. -/
theorem universal_vertex_channel_envelope
    {P κ_g κ_φ ngX ngY nφX nφY EX EY : ℝ}
    (hP : P = 6 * κ_g + 3 * κ_φ)
    (hEX : EX = 2 * ngX ^ 2 + nφX ^ 2) (hEY : EY = 2 * ngY ^ 2 + nφY ^ 2)
    (hEX_le : EX ≤ 1 / 3) (hEY_le : EY ≤ 1 / 3)
    (hngX : 0 ≤ ngX) (hngY : 0 ≤ ngY) (hnφX : 0 ≤ nφX) (hnφY : 0 ≤ nφY)
    (hkg : |κ_g| ≤ ngX * ngY) (hkφ : |κ_φ| ≤ nφX * nφY) :
    let Φ : ℝ := 3 * P - 3 * κ_g
    (|P - 12 * κ_g| ≤ 6 * ngX * ngY + 3 * nφX * nφY) ∧
    (6 * ngX * ngY + 3 * nφX * nφY ≤ 3 * Real.sqrt (EX * EY)) ∧
    (3 * Real.sqrt (EX * EY) ≤ 1) ∧
    ((11 * P - 1) / 4 ≤ (11 * P - 3 * Real.sqrt (EX * EY)) / 4) ∧
    ((11 * P - 3 * Real.sqrt (EX * EY)) / 4 ≤ Φ) ∧
    (Φ ≤ (11 * P + 3 * Real.sqrt (EX * EY)) / 4) ∧
    ((11 * P + 3 * Real.sqrt (EX * EY)) / 4 ≤ (11 * P + 1) / 4) := by
  intro Φ
  have h1 : |P - 12 * κ_g| ≤ 6 * ngX * ngY + 3 * nφX * nφY := by
    have hrew : P - 12 * κ_g = -(6 * κ_g) + 3 * κ_φ := by linarith
    rw [hrew]
    calc |-(6 * κ_g) + 3 * κ_φ|
        ≤ |-(6 * κ_g)| + |3 * κ_φ| := abs_add_le _ _
      _ = 6 * |κ_g| + 3 * |κ_φ| := by
            rw [abs_neg, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 6),
              abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      _ ≤ 6 * (ngX * ngY) + 3 * (nφX * nφY) := by linarith
      _ = 6 * ngX * ngY + 3 * nφX * nφY := by ring
  have h2 : 6 * ngX * ngY + 3 * nφX * nφY ≤ 3 * Real.sqrt (EX * EY) := by
    have hlhs_nn : 0 ≤ 2 * ngX * ngY + nφX * nφY := by positivity
    have hsq : (2 * ngX * ngY + nφX * nφY) ^ 2 ≤ EX * EY := by
      rw [hEX, hEY]
      have hlag : (2 * ngX ^ 2 + nφX ^ 2) * (2 * ngY ^ 2 + nφY ^ 2) -
          (2 * ngX * ngY + nφX * nφY) ^ 2 = 2 * (ngX * nφY - nφX * ngY) ^ 2 := by ring
      nlinarith [sq_nonneg (ngX * nφY - nφX * ngY)]
    have hsqrt : 2 * ngX * ngY + nφX * nφY ≤ Real.sqrt (EX * EY) := by
      rw [← Real.sqrt_sq hlhs_nn]
      exact Real.sqrt_le_sqrt hsq
    linarith
  have hEX_nn : 0 ≤ EX := by rw [hEX]; positivity
  have hEY_nn : 0 ≤ EY := by rw [hEY]; positivity
  have h3 : 3 * Real.sqrt (EX * EY) ≤ 1 := by
    have hprod : EX * EY ≤ 1 / 9 := by nlinarith
    have hsqrt : Real.sqrt (EX * EY) ≤ 1 / 3 := by
      calc Real.sqrt (EX * EY)
          ≤ Real.sqrt (1 / 9 : ℝ) := Real.sqrt_le_sqrt hprod
        _ = 1 / 3 := by
            rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 3)]
            norm_num
    linarith
  have hbound : |P - 12 * κ_g| ≤ 3 * Real.sqrt (EX * EY) := le_trans h1 h2
  have habs := abs_le.mp hbound
  refine ⟨h1, h2, h3, by linarith, ?_, ?_, by linarith⟩
  · show (11 * P - 3 * Real.sqrt (EX * EY)) / 4 ≤ 3 * P - 3 * κ_g
    linarith
  · show 3 * P - 3 * κ_g ≤ (11 * P + 3 * Real.sqrt (EX * EY)) / 4
    linarith

end MotifAnovaCore

section FiniteSupportHoeffdingAnova

/-!
### First-Principles Hoeffding–ANOVA Orthogonality on Any Finite State Space `Fin S` (`S ≥ 1`)

Proves the exact orthogonal decomposition `R(u, v) = g(u) + g(v) + φ(u, v)` and
3-vertex decomposition `K(u, v; w) = R(u, v) - g(w) + ε(u, v; w)` from scratch
over `Finset.univ : Finset (Fin S)`, giving an end-to-end zero-measure-theory
instantiation of Theorem 1(a, c, d).
-/

/-- Vertex hubness projection `g(u) = (1/S) ∑_v R(u, v)` on `Fin S`. -/
def hubProj {S : ℕ} (R : Fin S → Fin S → ℝ) (u : Fin S) : ℝ :=
  (1 / (S : ℝ)) * ∑ v : Fin S, R u v

/-- Pure pairwise interaction residual `φ(u, v) = R(u, v) - g(u) - g(v)` on `Fin S`. -/
def pairResid {S : ℕ} (R : Fin S → Fin S → ℝ) (u v : Fin S) : ℝ :=
  R u v - hubProj R u - hubProj R v

lemma sum_hubProj_eq_zero {S : ℕ} (R : Fin S → Fin S → ℝ)
    (hmean : ∑ u : Fin S, ∑ v : Fin S, R u v = 0) :
    ∑ u : Fin S, hubProj R u = 0 := by
  simp only [hubProj, ← Finset.mul_sum, hmean, mul_zero]

lemma sum_pairResid_right_eq_zero {S : ℕ} (hS : 1 ≤ S) (R : Fin S → Fin S → ℝ)
    (hmean : ∑ u : Fin S, ∑ v : Fin S, R u v = 0) (u : Fin S) :
    ∑ v : Fin S, pairResid R u v = 0 := by
  have hS_ne : (S : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ (S : ℝ) := by exact_mod_cast hS
    linarith
  unfold pairResid
  simp_rw [Finset.sum_sub_distrib]
  have h1 : ∑ _v : Fin S, hubProj R u = ∑ v : Fin S, R u v := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    unfold hubProj
    field_simp [hS_ne]
  rw [h1, sum_hubProj_eq_zero R hmean]
  ring

lemma sum_pairResid_left_eq_zero {S : ℕ} (hS : 1 ≤ S) (R : Fin S → Fin S → ℝ)
    (hsym : ∀ u v, R u v = R v u)
    (hmean : ∑ u : Fin S, ∑ v : Fin S, R u v = 0) (v : Fin S) :
    ∑ u : Fin S, pairResid R u v = 0 := by
  have hsym_phi : ∀ u w, pairResid R u w = pairResid R w u := by
    intro u w; unfold pairResid; rw [hsym u w]; ring
  simp_rw [hsym_phi]
  exact sum_pairResid_right_eq_zero hS R hmean v

/-- **Exact Cross-Representation Hoeffding–ANOVA Inner-Product Identity (Theorem 1(a)):**
For any two centered symmetric kernels `RX, RY` on `Fin S` (`S ≥ 1`),
`(1/S²) ∑_{u,v} RX(u,v) RY(u,v) = 2 · (1/S) ∑_u g_X(u) g_Y(u) + (1/S²) ∑_{u,v} φ_X(u,v) φ_Y(u,v)`. -/
theorem finite_anova_inner_product {S : ℕ} (hS : 1 ≤ S) (RX RY : Fin S → Fin S → ℝ)
    (hXsym : ∀ u v, RX u v = RX v u) (hYsym : ∀ u v, RY u v = RY v u)
    (hXmean : ∑ u : Fin S, ∑ v : Fin S, RX u v = 0)
    (hYmean : ∑ u : Fin S, ∑ v : Fin S, RY u v = 0) :
    (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, RX u v * RY u v =
      2 * ((1 / (S : ℝ)) * ∑ u : Fin S, hubProj RX u * hubProj RY u) +
      (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, pairResid RX u v * pairResid RY u v := by
  have hS_ne : (S : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ (S : ℝ) := by exact_mod_cast hS
    linarith
  have hgX0 := sum_hubProj_eq_zero RX hXmean
  have hgY0 := sum_hubProj_eq_zero RY hYmean
  have hφXr := sum_pairResid_right_eq_zero hS RX hXmean
  have hφXl := sum_pairResid_left_eq_zero hS RX hXsym hXmean
  have hφYr := sum_pairResid_right_eq_zero hS RY hYmean
  have hφYl := sum_pairResid_left_eq_zero hS RY hYsym hYmean
  have hdecomp : ∀ u v : Fin S,
      RX u v * RY u v =
        (hubProj RX u * hubProj RY u + hubProj RX v * hubProj RY v) +
        (hubProj RX u * hubProj RY v + hubProj RX v * hubProj RY u) +
        (hubProj RX u * pairResid RY u v + hubProj RX v * pairResid RY u v +
         pairResid RX u v * hubProj RY u + pairResid RX u v * hubProj RY v) +
        pairResid RX u v * pairResid RY u v := by
    intro u v
    have hX : RX u v = hubProj RX u + hubProj RX v + pairResid RX u v := by
      unfold pairResid; ring
    have hY : RY u v = hubProj RY u + hubProj RY v + pairResid RY u v := by
      unfold pairResid; ring
    rw [hX, hY]; ring
  simp_rw [hdecomp, Finset.sum_add_distrib]
  -- Cross terms vanish by orthogonality
  have c_uv : ∑ u : Fin S, ∑ v : Fin S, hubProj RX u * hubProj RY v = 0 := by
    simp_rw [← Finset.mul_sum, hgY0, mul_zero, Finset.sum_const_zero]
  have c_vu : ∑ u : Fin S, ∑ v : Fin S, hubProj RX v * hubProj RY u = 0 := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, hgY0, mul_zero, Finset.sum_const_zero]
  have c_gX_φY1 : ∑ u : Fin S, ∑ v : Fin S, hubProj RX u * pairResid RY u v = 0 := by
    simp_rw [← Finset.mul_sum, hφYr, mul_zero, Finset.sum_const_zero]
  have c_gX_φY2 : ∑ u : Fin S, ∑ v : Fin S, hubProj RX v * pairResid RY u v = 0 := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, hφYl, mul_zero, Finset.sum_const_zero]
  have c_φX_gY1 : ∑ u : Fin S, ∑ v : Fin S, pairResid RX u v * hubProj RY u = 0 := by
    simp_rw [← Finset.sum_mul, hφXr, zero_mul, Finset.sum_const_zero]
  have c_φX_gY2 : ∑ u : Fin S, ∑ v : Fin S, pairResid RX u v * hubProj RY v = 0 := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul, hφXl, zero_mul, Finset.sum_const_zero]
  have d1 : ∑ u : Fin S, ∑ _v : Fin S, hubProj RX u * hubProj RY u =
      (S : ℝ) * ∑ u : Fin S, hubProj RX u * hubProj RY u := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.mul_sum]
  have d2 : ∑ _u : Fin S, ∑ v : Fin S, hubProj RX v * hubProj RY v =
      (S : ℝ) * ∑ v : Fin S, hubProj RX v * hubProj RY v := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [d1, d2, c_uv, c_vu, c_gX_φY1, c_gX_φY2, c_φX_gY1, c_φX_gY2]
  field_simp [hS_ne]
  ring

/-- **Exact Marginal Energy Split (`E_S = 2 ‖g_S‖² + ‖φ_S‖²`):** -/
theorem finite_anova_energy_split {S : ℕ} (hS : 1 ≤ S) (R : Fin S → Fin S → ℝ)
    (hsym : ∀ u v, R u v = R v u)
    (hmean : ∑ u : Fin S, ∑ v : Fin S, R u v = 0) :
    (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (R u v) ^ 2 =
      2 * ((1 / (S : ℝ)) * ∑ u : Fin S, (hubProj R u) ^ 2) +
      (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid R u v) ^ 2 := by
  have h := finite_anova_inner_product hS R R hsym hsym hmean hmean
  simpa only [sq] using h

/-- **Exact 3-Vertex Motif `B` Orthogonal Decomposition (Theorem 1(a)):**
For `K_X(u, v; w) = R_X(u, v) - g_X(w) + ε_X(u, v; w)` and `K_Y(u, v; w) = R_Y(u, v) - g_Y(w) + ε_Y(u, v; w)`
where `ε_X, ε_Y` are doubly centered (`∑_w ε = 0` and `∑_{u,v} ε = 0`),
`B := 3 (1/S³) ∑_{u,v,w} K_X K_Y = P + 3 κ_g + 3 Z`. -/
theorem finite_motif_B_decomp {S : ℕ} (hS : 1 ≤ S)
    (RX RY : Fin S → Fin S → ℝ) (εX εY : Fin S → Fin S → Fin S → ℝ)
    (hXmean : ∑ u : Fin S, ∑ v : Fin S, RX u v = 0)
    (hYmean : ∑ u : Fin S, ∑ v : Fin S, RY u v = 0)
    (hεXw : ∀ u v : Fin S, ∑ w : Fin S, εX u v w = 0)
    (hεYw : ∀ u v : Fin S, ∑ w : Fin S, εY u v w = 0)
    (hεXuv : ∀ w : Fin S, ∑ u : Fin S, ∑ v : Fin S, εX u v w = 0)
    (hεYuv : ∀ w : Fin S, ∑ u : Fin S, ∑ v : Fin S, εY u v w = 0) :
    let KX := fun u v w => RX u v - hubProj RX w + εX u v w
    let KY := fun u v w => RY u v - hubProj RY w + εY u v w
    let P := 3 * ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, RX u v * RY u v)
    let κ_g := (1 / (S : ℝ)) * ∑ w : Fin S, hubProj RX w * hubProj RY w
    let Z := (1 / (S : ℝ) ^ 3) * ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, εX u v w * εY u v w
    3 * ((1 / (S : ℝ) ^ 3) * ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, KX u v w * KY u v w) =
      P + 3 * κ_g + 3 * Z := by
  intro KX KY P κ_g Z
  have hS_ne : (S : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ (S : ℝ) := by exact_mod_cast hS
    linarith
  have hgX0 := sum_hubProj_eq_zero RX hXmean
  have hgY0 := sum_hubProj_eq_zero RY hYmean
  have hexp : ∀ u v w : Fin S,
      KX u v w * KY u v w =
        (RX u v * RY u v + hubProj RX w * hubProj RY w + εX u v w * εY u v w) +
        (RX u v * εY u v w + εX u v w * RY u v -
         RX u v * hubProj RY w - hubProj RX w * RY u v -
         hubProj RX w * εY u v w - εX u v w * hubProj RY w) := by
    intro u v w; simp only [KX, KY]; ring
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib]
  -- Evaluate the 3 surviving sums
  have sR : ∑ u : Fin S, ∑ v : Fin S, ∑ _w : Fin S, RX u v * RY u v =
      (S : ℝ) * ∑ u : Fin S, ∑ v : Fin S, RX u v * RY u v := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.mul_sum]
  have sG : ∑ _u : Fin S, ∑ _v : Fin S, ∑ w : Fin S, hubProj RX w * hubProj RY w =
      (S : ℝ) ^ 2 * ∑ w : Fin S, hubProj RX w * hubProj RY w := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    ring
  -- All 6 cross sums vanish
  have x1 : ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, RX u v * hubProj RY w = 0 := by
    simp_rw [← Finset.mul_sum, hgY0, mul_zero, Finset.sum_const_zero]
  have x2 : ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, hubProj RX w * RY u v = 0 := by
    simp_rw [← Finset.sum_mul, hgX0, zero_mul, Finset.sum_const_zero]
  have x3 : ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, RX u v * εY u v w = 0 := by
    simp_rw [← Finset.mul_sum, hεYw, mul_zero, Finset.sum_const_zero]
  have x4 : ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, εX u v w * RY u v = 0 := by
    simp_rw [← Finset.sum_mul, hεXw, zero_mul, Finset.sum_const_zero]
  have x5 : ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, hubProj RX w * εY u v w = 0 := by
    trans ∑ w : Fin S, hubProj RX w * (∑ u : Fin S, ∑ v : Fin S, εY u v w)
    · calc ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, hubProj RX w * εY u v w
          = ∑ u : Fin S, ∑ w : Fin S, ∑ v : Fin S, hubProj RX w * εY u v w := by
              refine Finset.sum_congr rfl fun u _ => Finset.sum_comm
        _ = ∑ w : Fin S, ∑ u : Fin S, ∑ v : Fin S, hubProj RX w * εY u v w := Finset.sum_comm
        _ = ∑ w : Fin S, hubProj RX w * (∑ u : Fin S, ∑ v : Fin S, εY u v w) := by
              refine Finset.sum_congr rfl fun w _ => ?_
              simp_rw [← Finset.mul_sum]
    · simp [hεYuv]
  have x6 : ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, εX u v w * hubProj RY w = 0 := by
    trans ∑ w : Fin S, (∑ u : Fin S, ∑ v : Fin S, εX u v w) * hubProj RY w
    · calc ∑ u : Fin S, ∑ v : Fin S, ∑ w : Fin S, εX u v w * hubProj RY w
          = ∑ u : Fin S, ∑ w : Fin S, ∑ v : Fin S, εX u v w * hubProj RY w := by
              refine Finset.sum_congr rfl fun u _ => Finset.sum_comm
        _ = ∑ w : Fin S, ∑ u : Fin S, ∑ v : Fin S, εX u v w * hubProj RY w := Finset.sum_comm
        _ = ∑ w : Fin S, (∑ u : Fin S, ∑ v : Fin S, εX u v w) * hubProj RY w := by
              refine Finset.sum_congr rfl fun w _ => ?_
              simp_rw [← Finset.sum_mul]
    · simp [hεXuv]
  rw [sR, sG, x1, x2, x3, x4, x5, x6]
  simp only [P, κ_g, Z]
  field_simp [hS_ne]
  ring

/-- **End-to-End Finite-Support Motif-ANOVA Envelope (Theorem 1(a, d) instantiated on `Fin S`):**
For ANY finite state space `Fin S` (`S ≥ 1`) and ANY two centered symmetric kernels
`RX, RY : Fin S → Fin S → ℝ` with marginal rank energies `E_X, E_Y ≤ 1/3`,
the vertex-star channel `Φ := 3P - 3κ_g` obeys the exact universal two-sided envelope
`(11P - 1)/4 ≤ Φ ≤ (11P + 1)/4`. -/
theorem finite_motif_anova_envelope {S : ℕ} (hS : 1 ≤ S) (RX RY : Fin S → Fin S → ℝ)
    (hXsym : ∀ u v, RX u v = RX v u) (hYsym : ∀ u v, RY u v = RY v u)
    (hXmean : ∑ u : Fin S, ∑ v : Fin S, RX u v = 0)
    (hYmean : ∑ u : Fin S, ∑ v : Fin S, RY u v = 0)
    (hEX_le : (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (RX u v) ^ 2 ≤ 1 / 3)
    (hEY_le : (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (RY u v) ^ 2 ≤ 1 / 3) :
    let P := 3 * ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, RX u v * RY u v)
    let κ_g := (1 / (S : ℝ)) * ∑ u : Fin S, hubProj RX u * hubProj RY u
    let Φ := 3 * P - 3 * κ_g
    (11 * P - 1) / 4 ≤ Φ ∧ Φ ≤ (11 * P + 1) / 4 := by
  intro P κ_g Φ
  have hS_pos : (0 : ℝ) < (S : ℝ) := by
    have : (1 : ℝ) ≤ (S : ℝ) := by exact_mod_cast hS
    linarith
  let κ_φ := (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, pairResid RX u v * pairResid RY u v
  let EX := (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (RX u v) ^ 2
  let EY := (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (RY u v) ^ 2
  let ngX := Real.sqrt ((1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RX u) ^ 2)
  let ngY := Real.sqrt ((1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RY u) ^ 2)
  let nφX := Real.sqrt ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RX u v) ^ 2)
  let nφY := Real.sqrt ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RY u v) ^ 2)
  have hP_eq : P = 6 * κ_g + 3 * κ_φ := by
    have h := finite_anova_inner_product hS RX RY hXsym hYsym hXmean hYmean
    simp only [P, κ_g, κ_φ]; linarith
  have hEX_eq : EX = 2 * ngX ^ 2 + nφX ^ 2 := by
    have h := finite_anova_energy_split hS RX hXsym hXmean
    have h1 : ngX ^ 2 = (1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RX u) ^ 2 :=
      Real.sq_sqrt (mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    have h2 : nφX ^ 2 = (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RX u v) ^ 2 :=
      Real.sq_sqrt (mul_nonneg (by positivity)
        (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _))
    rw [h1, h2]; exact h
  have hEY_eq : EY = 2 * ngY ^ 2 + nφY ^ 2 := by
    have h := finite_anova_energy_split hS RY hYsym hYmean
    have h1 : ngY ^ 2 = (1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RY u) ^ 2 :=
      Real.sq_sqrt (mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    have h2 : nφY ^ 2 = (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RY u v) ^ 2 :=
      Real.sq_sqrt (mul_nonneg (by positivity)
        (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _))
    rw [h1, h2]; exact h
  -- Cauchy–Schwarz on κ_g
  have hkg : |κ_g| ≤ ngX * ngY := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin S))
      (hubProj RX) (hubProj RY)
    have hsq : κ_g ^ 2 ≤ (ngX * ngY) ^ 2 := by
      have h1 : ngX ^ 2 = (1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RX u) ^ 2 :=
        Real.sq_sqrt (mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
      have h2 : ngY ^ 2 = (1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RY u) ^ 2 :=
        Real.sq_sqrt (mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
      rw [mul_pow ngX ngY, h1, h2]
      simp only [κ_g]
      have hfac : ((1 / (S : ℝ)) * ∑ u : Fin S, hubProj RX u * hubProj RY u) ^ 2 =
          (1 / (S : ℝ)) ^ 2 * (∑ u : Fin S, hubProj RX u * hubProj RY u) ^ 2 := by ring
      have hfac2 : ((1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RX u) ^ 2) *
          ((1 / (S : ℝ)) * ∑ u : Fin S, (hubProj RY u) ^ 2) =
          (1 / (S : ℝ)) ^ 2 * ((∑ u : Fin S, (hubProj RX u) ^ 2) * (∑ u : Fin S, (hubProj RY u) ^ 2)) := by ring
      rw [hfac, hfac2]
      exact mul_le_mul_of_nonneg_left hcs (sq_nonneg _)
    have hnn : 0 ≤ ngX * ngY := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_sq hnn]
    exact Real.sqrt_le_sqrt hsq
  -- Cauchy–Schwarz on κ_φ (via product Finset Fin S × Fin S)
  have hkφ : |κ_φ| ≤ nφX * nφY := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin S × Fin S))
      (fun p => pairResid RX p.1 p.2) (fun p => pairResid RY p.1 p.2)
    simp only [Fintype.sum_prod_type] at hcs
    have hsq : κ_φ ^ 2 ≤ (nφX * nφY) ^ 2 := by
      have h1 : nφX ^ 2 = (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RX u v) ^ 2 :=
        Real.sq_sqrt (mul_nonneg (by positivity)
          (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _))
      have h2 : nφY ^ 2 = (1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RY u v) ^ 2 :=
        Real.sq_sqrt (mul_nonneg (by positivity)
          (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _))
      rw [mul_pow nφX nφY, h1, h2]
      simp only [κ_φ]
      have hfac : ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, pairResid RX u v * pairResid RY u v) ^ 2 =
          (1 / (S : ℝ) ^ 2) ^ 2 * (∑ u : Fin S, ∑ v : Fin S, pairResid RX u v * pairResid RY u v) ^ 2 := by ring
      have hfac2 : ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RX u v) ^ 2) *
          ((1 / (S : ℝ) ^ 2) * ∑ u : Fin S, ∑ v : Fin S, (pairResid RY u v) ^ 2) =
          (1 / (S : ℝ) ^ 2) ^ 2 * ((∑ u : Fin S, ∑ v : Fin S, (pairResid RX u v) ^ 2) *
            (∑ u : Fin S, ∑ v : Fin S, (pairResid RY u v) ^ 2)) := by ring
      rw [hfac, hfac2]
      exact mul_le_mul_of_nonneg_left hcs (sq_nonneg _)
    have hnn : 0 ≤ nφX * nφY := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_sq hnn]
    exact Real.sqrt_le_sqrt hsq
  have henv := universal_vertex_channel_envelope hP_eq hEX_eq hEY_eq hEX_le hEY_le
    (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) hkg hkφ
  exact ⟨le_trans henv.2.2.2.1 henv.2.2.2.2.1, le_trans henv.2.2.2.2.2.1 henv.2.2.2.2.2.2⟩

end FiniteSupportHoeffdingAnova

end

end GenesisFormal.FiniteRSA

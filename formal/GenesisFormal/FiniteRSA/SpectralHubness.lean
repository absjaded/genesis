import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic

/-!
# Spectral Hubness and Category-Adjustment Phase Transition (Finite-Sample RSA)

Formalizes the universal finite-sample algebraic core of the Finite-Sample RSA manuscript (Section 4)
(Lemmas 1–2 and Theorem 2(a)), backing `genesis_core.embodied.spectral_rsa`:

1. **Quadratic projection identity (Lemma 1, eq. (15)):** Exact decomposition of
   edge-pair overlap sums on the complete graph `K_n` into `‖x‖₂²` and
   `‖M_inc x‖₂²` for every symmetric zero-diagonal zero-sum edge function `x`.
2. **Sharp line-graph spectral bound (Lemma 1, eq. (16)):** For all `n ≥ 3`,
   `0 ≤ ‖M_inc x‖₂² ≤ (n - 2) ‖x‖₂²`, with exact equality characterizations
   (`ker(M_inc)` at `0` and centered vertex-additive `h_i + h_j` at `n - 2`),
   proving `η(x) ∈ [0, 1]` universally.
3. **Deterministic partial-correlation perturbation bound (Lemma 2):**
   `|r_partial - r| ≤ a² + b² + |ab| ≤ (3/2)(a² + b²)`.
4. **Balanced category-adjustment identities and `O(n⁻²)` ceiling (Theorem 2(a)):**
   Exact vertex orthogonality `(M_inc z)_i = 0` for equal-sized `C`-class
   partitions `n = C m`, exact `v₁ - v₂ < 0`, `K(n) = 2 / (n (n - 3))`,
   `𝔼_π[a²] = (2 / (n (n - 3))) (1 - η(x))`, and the general `v₁ ≤ v₂` bound
   `K(n) ≤ 8 / (n (n - 1))`.
-/

namespace GenesisFormal.FiniteRSA

open scoped BigOperators

noncomputable section

section GraphOperators

/-- Vertex incidence sum `(M_inc x)_i = ∑_{j} x_{i,j}` on `K_n` (equals `∑_{j ≠ i} x_{i,j}` when `x i i = 0`). -/
def rowSum {n : ℕ} (x : Fin n → Fin n → ℝ) (i : Fin n) : ℝ :=
  ∑ j : Fin n, x i j

/-- Undirected edge sum `∑_{e ∈ E(K_n)} x_e = (1/2) ∑_{i,j} x_{i,j}` (for symmetric zero-diagonal `x`). -/
def edgeSum {n : ℕ} (x : Fin n → Fin n → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, x i j

/-- Squared Euclidean edge norm `‖x‖₂² = ∑_{e ∈ E(K_n)} x_e² = (1/2) ∑_{i,j} x_{i,j}²`. -/
def edgeNormSq {n : ℕ} (x : Fin n → Fin n → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, (x i j) ^ 2

/-- Squared incidence norm `‖M_inc x‖₂² = ∑_i (rowSum x i)²`. -/
def incNormSq {n : ℕ} (x : Fin n → Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (rowSum x i) ^ 2

/-- Sum of `x_e x_f` over ordered adjacent edge pairs `|e ∩ f| = 1` (assuming `x i i = 0`). -/
def adjPairSum {n : ℕ} (x : Fin n → Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, if j ≠ k then x i j * x i k else 0

/-- Sum of `x_e x_f` over ordered disjoint edge pairs `e ∩ f = ∅` (assuming symmetric zero-diagonal `x`). -/
def disjPairSum {n : ℕ} (x : Fin n → Fin n → ℝ) : ℝ :=
  (1 / 4 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
    if (i ≠ k ∧ i ≠ l ∧ j ≠ k ∧ j ≠ l) then x i j * x k l else 0

/-- Normalized vertex-hubness energy `η(x) = ‖M_inc x‖₂² / ((n - 2) ‖x‖₂²)`. -/
def eta {n : ℕ} (x : Fin n → Fin n → ℝ) : ℝ :=
  incNormSq x / (((n : ℝ) - 2) * edgeNormSq x)

lemma sum_rowSum_eq_two_mul_edgeSum {n : ℕ} (x : Fin n → Fin n → ℝ) :
    ∑ i : Fin n, rowSum x i = 2 * edgeSum x := by
  simp only [rowSum, edgeSum]
  ring

lemma edgeNormSq_nonneg {n : ℕ} (x : Fin n → Fin n → ℝ) : 0 ≤ edgeNormSq x := by
  unfold edgeNormSq
  positivity

lemma incNormSq_nonneg {n : ℕ} (x : Fin n → Fin n → ℝ) : 0 ≤ incNormSq x := by
  unfold incNormSq
  positivity

lemma incNormSq_eq_zero_iff {n : ℕ} (x : Fin n → Fin n → ℝ) :
    incNormSq x = 0 ↔ ∀ i : Fin n, rowSum x i = 0 := by
  unfold incNormSq
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (rowSum x i))]
  constructor
  · intro h i
    exact sq_eq_zero_iff.mp (h i (Finset.mem_univ i))
  · intro h i _
    simp [h i]

/-- Exact adjacent-pair sum identity: `∑_{e ∼ f} x_e x_f = ‖M_inc x‖₂² - 2 ‖x‖₂²`. -/
theorem adjPairSum_eq {n : ℕ} (x : Fin n → Fin n → ℝ) :
    adjPairSum x = incNormSq x - 2 * edgeNormSq x := by
  have h1 : incNormSq x = 2 * edgeNormSq x + adjPairSum x := by
    unfold incNormSq edgeNormSq adjPairSum rowSum
    have htwo : 2 * ((1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, (x i j) ^ 2) =
        ∑ i : Fin n, ∑ j : Fin n, (x i j) ^ 2 := by ring
    rw [htwo, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [sq, Finset.sum_mul]
    simp_rw [Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hsplit : ∑ k : Fin n, x i j * x i k =
        (∑ k : Fin n, if j = k then x i j * x i k else 0) +
        (∑ k : Fin n, if j ≠ k then x i j * x i k else 0) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      by_cases hjk : j = k <;> simp [hjk]
    rw [hsplit]
    congr 1
    simp [sq]
  linarith

/-- Exact four-index overlap partition of `(edgeSum x)²` into identical, adjacent, and disjoint edge pairs. -/
theorem edgeSum_sq_decomposition {n : ℕ} (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0) :
    (edgeSum x) ^ 2 = edgeNormSq x + adjPairSum x + disjPairSum x := by
  have h4 : 4 * (edgeSum x) ^ 2 =
      ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n, x i j * x k l := by
    unfold edgeSum
    have hsq : 4 * ((1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, x i j) ^ 2 =
        (∑ i : Fin n, ∑ j : Fin n, x i j) * (∑ k : Fin n, ∑ l : Fin n, x k l) := by ring
    rw [hsq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
  have hpoint : ∀ i j k l : Fin n,
      x i j * x k l =
        (if (i = k ∧ j = l) ∨ (i = l ∧ j = k) then x i j * x k l else 0) +
        ((if i = k ∧ j ≠ l then x i j * x k l else 0) +
         (if i = l ∧ j ≠ k then x i j * x k l else 0) +
         (if j = k ∧ i ≠ l then x i j * x k l else 0) +
         (if j = l ∧ i ≠ k then x i j * x k l else 0)) +
        (if i ≠ k ∧ i ≠ l ∧ j ≠ k ∧ j ≠ l then x i j * x k l else 0) := by
    intro i j k l
    by_cases hij : i = j
    · subst hij; simp [hx_diag]
    by_cases hkl : k = l
    · subst hkl; simp [hx_diag]
    by_cases hik : i = k
    · subst hik
      have hil : i ≠ l := hkl
      have hjk : j ≠ i := Ne.symm hij
      by_cases hjl : j = l
      · subst hjl; simp [hij, hjk]
      · simp [hil, hjk, hjl]
    · by_cases hil : i = l
      · subst hil
        have hjl : j ≠ i := Ne.symm hij
        by_cases hjk : j = k
        · subst hjk; simp [hik, hjl]
        · simp [hik, hjk, hjl]
      · by_cases hjk : j = k
        · subst hjk
          have hjl : j ≠ l := hkl
          simp [hik, hil, hjl]
        · by_cases hjl : j = l
          · subst hjl
            simp [hik, hil, hjk]
          · simp [hik, hil, hjk, hjl]
  have hsum_same :
      ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if (i = k ∧ j = l) ∨ (i = l ∧ j = k) then x i j * x k l else 0) =
      4 * edgeNormSq x := by
    have h_eq : ∀ i j k l : Fin n,
        (if (i = k ∧ j = l) ∨ (i = l ∧ j = k) then x i j * x k l else 0) =
        (if i = k ∧ j = l then x i j * x k l else 0) +
        (if i = l ∧ j = k then x i j * x k l else 0) := by
      intro i j k l
      by_cases hij : i = j
      · subst hij; simp [hx_diag]
      by_cases h1 : i = k ∧ j = l <;> by_cases h2 : i = l ∧ j = k
      · exfalso; exact hij (h1.1.trans h2.2.symm)
      · rw [if_pos (Or.inl h1), if_pos h1, if_neg h2]; ring
      · rw [if_pos (Or.inr h2), if_neg h1, if_pos h2]; ring
      · rw [if_neg (by tauto), if_neg h1, if_neg h2]; ring
    simp_rw [h_eq, Finset.sum_add_distrib]
    have s1 : ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if i = k ∧ j = l then x i j * x k l else 0) =
        ∑ i : Fin n, ∑ j : Fin n, (x i j) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      trans ∑ k : Fin n, if i = k then (x i j) ^ 2 else 0
      · refine Finset.sum_congr rfl fun k _ => ?_
        by_cases hik : i = k
        · subst hik; simp [sq]
        · simp [hik]
      · simp
    have s2 : ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if i = l ∧ j = k then x i j * x k l else 0) =
        ∑ i : Fin n, ∑ j : Fin n, (x i j) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      trans ∑ k : Fin n, if j = k then (x i j) ^ 2 else 0
      · refine Finset.sum_congr rfl fun k _ => ?_
        by_cases hjk : j = k
        · subst hjk
          simp [hx_sym j i, sq]
        · simp [hjk]
      · simp
    rw [s1, s2]
    unfold edgeNormSq
    ring
  have hsum_adj1 :
      ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if i = k ∧ j ≠ l then x i j * x k l else 0) = adjPairSum x := by
    unfold adjPairSum
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases hjl : j = l
    · subst hjl; simp
    · simp [hjl]
  have hsum_adj2 :
      ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if i = l ∧ j ≠ k then x i j * x k l else 0) = adjPairSum x := by
    unfold adjPairSum
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hjk : j = k
    · subst hjk; simp
    · simp [hjk, hx_sym k i]
  have hsum_adj3 :
      ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if j = k ∧ i ≠ l then x i j * x k l else 0) = adjPairSum x := by
    rw [Finset.sum_comm]
    unfold adjPairSum
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases hil : i = l
    · subst hil; simp
    · simp [hil, hx_sym i j]
  have hsum_adj4 :
      ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
        (if j = l ∧ i ≠ k then x i j * x k l else 0) = adjPairSum x := by
    rw [Finset.sum_comm]
    unfold adjPairSum
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hik : i = k
    · subst hik; simp
    · simp [hik, hx_sym i j, hx_sym k j]
  have htotal :
      4 * (edgeSum x) ^ 2 = 4 * edgeNormSq x + 4 * adjPairSum x + 4 * disjPairSum x := by
    rw [h4]
    have hp : ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n, x i j * x k l =
        (∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
          if (i = k ∧ j = l) ∨ (i = l ∧ j = k) then x i j * x k l else 0) +
        ((∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
            if i = k ∧ j ≠ l then x i j * x k l else 0) +
         (∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
            if i = l ∧ j ≠ k then x i j * x k l else 0) +
         (∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
            if j = k ∧ i ≠ l then x i j * x k l else 0) +
         (∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
            if j = l ∧ i ≠ k then x i j * x k l else 0)) +
        (∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ l : Fin n,
          if i ≠ k ∧ i ≠ l ∧ j ≠ k ∧ j ≠ l then x i j * x k l else 0) := by
      simp_rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
        Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => hpoint i j k l
    rw [hp, hsum_same, hsum_adj1, hsum_adj2, hsum_adj3, hsum_adj4]
    unfold disjPairSum
    ring
  linarith

/-- For zero-sum symmetric zero-diagonal `x`, `∑_{e ∩ f = ∅} x_e x_f = ‖x‖₂² - ‖M_inc x‖₂²`. -/
theorem disjPairSum_eq_of_zero_sum {n : ℕ} (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0)
    (hx_zero : edgeSum x = 0) :
    disjPairSum x = edgeNormSq x - incNormSq x := by
  have h1 := edgeSum_sq_decomposition x hx_sym hx_diag
  have h2 := adjPairSum_eq x
  rw [hx_zero] at h1
  linarith

/-- **Lemma 1 (eq. (15), Quadratic Projection Identity):**
For any zero-sum symmetric zero-diagonal edge vector `x` on `K_n` and pair covariances `(v₀, v₁, v₂)`,
`v₀ ‖x‖₂² + v₁ ∑_{e ∼ f} x_e x_f + v₂ ∑_{e ∩ f = ∅} x_e x_f = (v₀ - 2v₁ + v₂) ‖x‖₂² + (v₁ - v₂) ‖M_inc x‖₂²`. -/
theorem quadratic_projection_identity {n : ℕ} (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0)
    (hx_zero : edgeSum x = 0) (v₀ v₁ v₂ : ℝ) :
    v₀ * edgeNormSq x + v₁ * adjPairSum x + v₂ * disjPairSum x =
      (v₀ - 2 * v₁ + v₂) * edgeNormSq x + (v₁ - v₂) * incNormSq x := by
  rw [adjPairSum_eq x, disjPairSum_eq_of_zero_sum x hx_sym hx_diag hx_zero]
  ring

/-- Orthogonal decomposition of a zero-sum edge vector onto the vertex-additive subspace `h_i + h_j`:
for `h_i = s_i(x) / (n - 2)`, `(1/2) ∑_{i ≠ j} (x_{ij} - (h_i + h_j))² = ‖x‖₂² - ‖M_inc x‖₂² / (n - 2)`. -/
theorem vertex_additive_residual_sq {n : ℕ} (hn : 3 ≤ n) (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0)
    (hx_zero : edgeSum x = 0) :
    let h : Fin n → ℝ := fun i => rowSum x i / ((n : ℝ) - 2)
    (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, (if i ≠ j then (x i j - (h i + h j)) ^ 2 else 0) =
      edgeNormSq x - incNormSq x / ((n : ℝ) - 2) := by
  intro h
  have hn2_pos : (0 : ℝ) < (n : ℝ) - 2 := by
    have : (3 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith
  have hn2_ne : ((n : ℝ) - 2) ≠ 0 := ne_of_gt hn2_pos
  have hsum_s : ∑ i : Fin n, rowSum x i = 0 := by
    rw [sum_rowSum_eq_two_mul_edgeSum, hx_zero]; ring
  have hsum_h : ∑ i : Fin n, h i = 0 := by
    simp only [h, ← Finset.sum_div, hsum_s, zero_div]
  have hsum_h_sq : ∑ i : Fin n, (h i) ^ 2 = incNormSq x / ((n : ℝ) - 2) ^ 2 := by
    simp only [h, div_pow, ← Finset.sum_div, incNormSq]
  have hexp : ∀ i j : Fin n,
      (if i ≠ j then (x i j - (h i + h j)) ^ 2 else 0) =
        (if i ≠ j then (x i j) ^ 2 else 0) -
        2 * (if i ≠ j then x i j * (h i + h j) else 0) +
        (if i ≠ j then (h i + h j) ^ 2 else 0) := by
    intro i j
    by_cases hij : i ≠ j
    · simp [hij]; ring
    · simp [hij]
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have t1 : ∑ i : Fin n, ∑ j : Fin n, (if i ≠ j then (x i j) ^ 2 else 0) = 2 * edgeNormSq x := by
    unfold edgeNormSq
    have : ∑ i : Fin n, ∑ j : Fin n, (if i ≠ j then (x i j) ^ 2 else 0) =
        ∑ i : Fin n, ∑ j : Fin n, (x i j) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      by_cases hij : i ≠ j
      · simp [hij]
      · push Not at hij; subst hij; simp [hx_diag]
    rw [this]; ring
  have t2 : ∑ i : Fin n, ∑ j : Fin n, (if i ≠ j then x i j * (h i + h j) else 0) =
      2 * incNormSq x / ((n : ℝ) - 2) := by
    have hdrop : ∀ i j : Fin n,
        (if i ≠ j then x i j * (h i + h j) else 0) = x i j * h i + x i j * h j := by
      intro i j
      by_cases hij : i ≠ j
      · simp [hij]; ring
      · push Not at hij; subst hij; simp [hx_diag]
    simp_rw [hdrop, Finset.sum_add_distrib]
    have p1 : ∑ i : Fin n, ∑ j : Fin n, x i j * h i = incNormSq x / ((n : ℝ) - 2) := by
      calc ∑ i : Fin n, ∑ j : Fin n, x i j * h i
          = ∑ i : Fin n, (∑ j : Fin n, x i j) * h i := by
              refine Finset.sum_congr rfl fun i _ => (Finset.sum_mul _ _ _).symm
        _ = ∑ i : Fin n, (rowSum x i) ^ 2 / ((n : ℝ) - 2) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              simp only [h, rowSum]; ring
        _ = incNormSq x / ((n : ℝ) - 2) := by
              rw [← Finset.sum_div]; rfl
    have p2 : ∑ i : Fin n, ∑ j : Fin n, x i j * h j = incNormSq x / ((n : ℝ) - 2) := by
      rw [Finset.sum_comm]
      calc ∑ j : Fin n, ∑ i : Fin n, x i j * h j
          = ∑ j : Fin n, ∑ i : Fin n, x j i * h j := by
              refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by rw [hx_sym]
        _ = incNormSq x / ((n : ℝ) - 2) := p1
    rw [p1, p2]; ring
  have t3 : ∑ i : Fin n, ∑ j : Fin n, (if i ≠ j then (h i + h j) ^ 2 else 0) =
      2 * incNormSq x / ((n : ℝ) - 2) := by
    have hsplit : ∀ i j : Fin n,
        (if i ≠ j then (h i + h j) ^ 2 else 0) =
          (h i + h j) ^ 2 - (if i = j then (h i + h j) ^ 2 else 0) := by
      intro i j
      by_cases hij : i = j <;> simp [hij]
    simp_rw [hsplit, Finset.sum_sub_distrib]
    have sall : ∑ i : Fin n, ∑ j : Fin n, (h i + h j) ^ 2 =
        2 * (n : ℝ) * ∑ i : Fin n, (h i) ^ 2 := by
      have hex : ∀ i j : Fin n, (h i + h j) ^ 2 = (h i) ^ 2 + 2 * (h i * h j) + (h j) ^ 2 :=
        fun i j => by ring
      simp_rw [hex, Finset.sum_add_distrib, ← Finset.mul_sum]
      have s_const1 : ∑ i : Fin n, ∑ _j : Fin n, (h i) ^ 2 = (n : ℝ) * ∑ i : Fin n, (h i) ^ 2 := by
        simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.mul_sum]
      have s_const2 : ∑ _i : Fin n, ∑ j : Fin n, (h j) ^ 2 = (n : ℝ) * ∑ j : Fin n, (h j) ^ 2 := by
        simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [s_const1, s_const2, hsum_h]
      simp
      ring
    have sdiag : ∑ i : Fin n, ∑ j : Fin n, (if i = j then (h i + h j) ^ 2 else 0) =
        4 * ∑ i : Fin n, (h i) ^ 2 := by
      calc ∑ i : Fin n, ∑ j : Fin n, (if i = j then (h i + h j) ^ 2 else 0)
          = ∑ i : Fin n, (h i + h i) ^ 2 := by
              refine Finset.sum_congr rfl fun i _ => by simp
        _ = ∑ i : Fin n, 4 * (h i) ^ 2 := by
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = 4 * ∑ i : Fin n, (h i) ^ 2 := (Finset.mul_sum _ _ _).symm
    rw [sall, sdiag, hsum_h_sq]
    field_simp [hn2_ne]
    ring
  rw [t1, t2, t3]
  field_simp [hn2_ne]
  ring

/-- **Lemma 1 (eq. (16), Sharp Line-Graph Spectral Bound):**
For all `n ≥ 3` and every zero-sum symmetric zero-diagonal `x` on `K_n`,
`‖M_inc x‖₂² ≤ (n - 2) ‖x‖₂²`. -/
theorem incNormSq_le_line_graph_bound {n : ℕ} (hn : 3 ≤ n) (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0)
    (hx_zero : edgeSum x = 0) :
    incNormSq x ≤ ((n : ℝ) - 2) * edgeNormSq x := by
  have hn2_pos : (0 : ℝ) < (n : ℝ) - 2 := by
    have : (3 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith
  have hres := vertex_additive_residual_sq hn x hx_sym hx_diag hx_zero
  have hnn : 0 ≤ (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n,
      (if i ≠ j then (x i j - (rowSum x i / ((n : ℝ) - 2) + rowSum x j / ((n : ℝ) - 2))) ^ 2 else 0) := by
    apply mul_nonneg (by positivity)
    refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
    split_ifs <;> positivity
  have hdiv : incNormSq x / ((n : ℝ) - 2) ≤ edgeNormSq x := by linarith
  have hle := (div_le_iff₀ hn2_pos).mp hdiv
  linarith

/-- **Lemma 1 (Exact Equality Characterization):**
For `n ≥ 3` and zero-sum symmetric zero-diagonal `x`,
`‖M_inc x‖₂² = (n - 2) ‖x‖₂²` iff `x_{ij} = h_i + h_j` (`i ≠ j`) for some centered vertex score `h` (`∑ h_i = 0`). -/
theorem incNormSq_eq_bound_iff {n : ℕ} (hn : 3 ≤ n) (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0)
    (hx_zero : edgeSum x = 0) :
    incNormSq x = ((n : ℝ) - 2) * edgeNormSq x ↔
      ∃ h : Fin n → ℝ, (∑ i : Fin n, h i = 0) ∧ (∀ i j : Fin n, i ≠ j → x i j = h i + h j) := by
  have hn2_pos : (0 : ℝ) < (n : ℝ) - 2 := by
    have : (3 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith
  have hn2_ne : ((n : ℝ) - 2) ≠ 0 := ne_of_gt hn2_pos
  constructor
  · intro heq
    let h : Fin n → ℝ := fun i => rowSum x i / ((n : ℝ) - 2)
    refine ⟨h, ?_, ?_⟩
    · simp only [h, ← Finset.sum_div, sum_rowSum_eq_two_mul_edgeSum, hx_zero]; ring
    · have hres := vertex_additive_residual_sq hn x hx_sym hx_diag hx_zero
      have hrhs : edgeNormSq x - incNormSq x / ((n : ℝ) - 2) = 0 := by
        rw [heq]; field_simp [hn2_ne]; ring
      have hzero_sum : ∑ i : Fin n, ∑ j : Fin n,
          (if i ≠ j then (x i j - (h i + h j)) ^ 2 else 0) = 0 := by
        linarith
      intro i j hij
      have hnonneg : ∀ a ∈ (Finset.univ : Finset (Fin n)),
          0 ≤ ∑ b : Fin n, (if a ≠ b then (x a b - (h a + h b)) ^ 2 else 0) := by
        intro a _
        refine Finset.sum_nonneg fun b _ => ?_
        split_ifs <;> positivity
      have hi := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hzero_sum i (Finset.mem_univ i)
      have hnonneg_j : ∀ b ∈ (Finset.univ : Finset (Fin n)),
          0 ≤ (if i ≠ b then (x i b - (h i + h b)) ^ 2 else 0) := by
        intro b _; split_ifs <;> positivity
      have hj := (Finset.sum_eq_zero_iff_of_nonneg hnonneg_j).mp hi j (Finset.mem_univ j)
      rw [if_pos hij] at hj
      linarith [sq_eq_zero_iff.mp hj]
  · rintro ⟨h, hsum_h, hx_add⟩
    have hrow : ∀ i : Fin n, rowSum x i = ((n : ℝ) - 2) * h i := by
      intro i
      unfold rowSum
      have hrewrite : ∀ j : Fin n, x i j = (h i + h j) - (if i = j then (h i + h j) else 0) := by
        intro j
        by_cases hij : i = j
        · subst hij; simp [hx_diag]
        · simp [hij, hx_add i j hij]
      simp_rw [hrewrite, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      have h1 : ∑ _j : Fin n, h i = (n : ℝ) * h i := by
        simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [h1, hsum_h]
      simp
      ring
    have h_eq : ∀ i : Fin n, rowSum x i / ((n : ℝ) - 2) = h i := by
      intro i; rw [hrow i]; field_simp [hn2_ne]
    have hres := vertex_additive_residual_sq hn x hx_sym hx_diag hx_zero
    have hzero : (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n,
        (if i ≠ j then (x i j - (rowSum x i / ((n : ℝ) - 2) + rowSum x j / ((n : ℝ) - 2))) ^ 2 else 0) = 0 := by
      have : ∀ i j : Fin n,
          (if i ≠ j then (x i j - (rowSum x i / ((n : ℝ) - 2) + rowSum x j / ((n : ℝ) - 2))) ^ 2 else 0) = 0 := by
        intro i j
        by_cases hij : i ≠ j
        · simp [hij, h_eq i, h_eq j, hx_add i j hij]
        · simp [hij]
      simp [this]
    have hdiv : incNormSq x / ((n : ℝ) - 2) = edgeNormSq x := by linarith
    exact (div_eq_iff hn2_ne).mp hdiv |>.trans (mul_comm _ _)

/-- **Universal Hubness Energy Range (Finite-Sample RSA, eq. (17)):**
For all `n ≥ 3` and every nonzero zero-sum symmetric zero-diagonal `x`, `η(x) ∈ [0, 1]`. -/
theorem eta_mem_Icc {n : ℕ} (hn : 3 ≤ n) (x : Fin n → Fin n → ℝ)
    (hx_sym : ∀ i j, x i j = x j i) (hx_diag : ∀ i, x i i = 0)
    (hx_zero : edgeSum x = 0) (hx_pos : 0 < edgeNormSq x) :
    0 ≤ eta x ∧ eta x ≤ 1 := by
  have hn2_pos : (0 : ℝ) < (n : ℝ) - 2 := by
    have : (3 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith
  have hdenom : 0 < ((n : ℝ) - 2) * edgeNormSq x := mul_pos hn2_pos hx_pos
  unfold eta
  constructor
  · exact div_nonneg (incNormSq_nonneg x) (le_of_lt hdenom)
  · rw [div_le_one hdenom]
    exact incNormSq_le_line_graph_bound hn x hx_sym hx_diag hx_zero

end GraphOperators

section PartialCorrelationBound

/-- Elementary square-root inequality used in both Proposition 1 and Lemma 2:
`1 - √((1 - α)(1 - β)) ≤ α + β` for all `α, β ∈ [0, 1]`. -/
theorem one_sub_sqrt_mul_le {α β : ℝ} (hα0 : 0 ≤ α) (_hα1 : α ≤ 1)
    (hβ0 : 0 ≤ β) (_hβ1 : β ≤ 1) :
    1 - Real.sqrt ((1 - α) * (1 - β)) ≤ α + β := by
  by_cases hsum : 1 ≤ α + β
  · have hsq : 0 ≤ Real.sqrt ((1 - α) * (1 - β)) := Real.sqrt_nonneg _
    linarith
  · push Not at hsum
    have hle : (1 - α - β) ^ 2 ≤ (1 - α) * (1 - β) := by
      have hprod : 0 ≤ α * β := mul_nonneg hα0 hβ0
      nlinarith
    have hsqrt : 1 - α - β ≤ Real.sqrt ((1 - α) * (1 - β)) := by
      rw [← Real.sqrt_sq (by linarith : 0 ≤ 1 - α - β)]
      exact Real.sqrt_le_sqrt hle
    linarith

/-- **Lemma 2 (Deterministic Partial-Correlation Perturbation Bound — interior case):**
Whenever `|a| < 1`, `|b| < 1`, and `|r_part| ≤ 1` with `r_part = (r - ab) / √((1 - a²)(1 - b²))`,
`|r_part - r| ≤ a² + b² + |ab| ≤ (3/2)(a² + b²)`. -/
theorem partial_corr_perturbation_bound {r a b : ℝ}
    (ha : |a| < 1) (hb : |b| < 1)
    (hr_part_le : |(r - a * b) / Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))| ≤ 1) :
    let r_part := (r - a * b) / Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))
    |r_part - r| ≤ a ^ 2 + b ^ 2 + |a * b| ∧
    |r_part - r| ≤ (3 / 2 : ℝ) * (a ^ 2 + b ^ 2) := by
  intro r_part
  have ha2_lt : a ^ 2 < 1 := by nlinarith [abs_lt.mp ha]
  have hb2_lt : b ^ 2 < 1 := by nlinarith [abs_lt.mp hb]
  have hprod_pos : 0 < (1 - a ^ 2) * (1 - b ^ 2) := mul_pos (by linarith) (by linarith)
  have hs_pos : 0 < Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2)) := Real.sqrt_pos.mpr hprod_pos
  have hs_ne : Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2)) ≠ 0 := ne_of_gt hs_pos
  have hdecomp : r_part - r = r_part * (1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))) - a * b := by
    have hmul : r_part * Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2)) = r - a * b :=
      div_mul_cancel₀ _ hs_ne
    linarith
  have hsqrt_le_one : Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2)) ≤ 1 := by
    have h1 : (1 - a ^ 2) * (1 - b ^ 2) ≤ 1 := by nlinarith [sq_nonneg a, sq_nonneg b]
    calc Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))
        ≤ Real.sqrt 1 := Real.sqrt_le_sqrt h1
      _ = 1 := Real.sqrt_one
  have h1s_abs : |1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))| =
      1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2)) := abs_of_nonneg (by linarith)
  have h1 : |r_part - r| ≤ a ^ 2 + b ^ 2 + |a * b| := by
    rw [hdecomp]
    calc |r_part * (1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))) - a * b|
        ≤ |r_part * (1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2)))| + |a * b| := abs_sub _ _
      _ = |r_part| * |1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))| + |a * b| := by rw [abs_mul]
      _ = |r_part| * (1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))) + |a * b| := by rw [h1s_abs]
      _ ≤ 1 * (1 - Real.sqrt ((1 - a ^ 2) * (1 - b ^ 2))) + |a * b| := by
            gcongr
            linarith
      _ ≤ a ^ 2 + b ^ 2 + |a * b| := by
            have := one_sub_sqrt_mul_le (sq_nonneg a) (le_of_lt ha2_lt) (sq_nonneg b) (le_of_lt hb2_lt)
            linarith
  have hab_le : |a * b| ≤ (1 / 2 : ℝ) * (a ^ 2 + b ^ 2) := by
    rw [abs_mul]
    have hsq : 0 ≤ (|a| - |b|) ^ 2 := sq_nonneg _
    have ha2 : |a| ^ 2 = a ^ 2 := sq_abs a
    have hb2 : |b| ^ 2 = b ^ 2 := sq_abs b
    nlinarith
  exact ⟨h1, by linarith⟩

/-- **Lemma 2 (degenerate boundary case):** If `|a| = 1` or `|b| = 1`, then `r = ab` and `r_part = 0`,
so `|0 - r| = |ab| ≤ a² + b² + |ab| ≤ (3/2)(a² + b²)`. -/
theorem partial_corr_perturbation_bound_boundary {r a b : ℝ} (hr : r = a * b) :
    |(0 : ℝ) - r| ≤ a ^ 2 + b ^ 2 + |a * b| ∧
    |(0 : ℝ) - r| ≤ (3 / 2 : ℝ) * (a ^ 2 + b ^ 2) := by
  rw [hr, zero_sub, abs_neg]
  have h1 : |a * b| ≤ a ^ 2 + b ^ 2 + |a * b| := by nlinarith [sq_nonneg a, sq_nonneg b]
  have h2 : |a * b| ≤ (1 / 2 : ℝ) * (a ^ 2 + b ^ 2) := by
    rw [abs_mul]
    have hsq : 0 ≤ (|a| - |b|) ^ 2 := sq_nonneg _
    nlinarith [sq_abs a, sq_abs b]
  exact ⟨h1, by nlinarith [sq_nonneg a, sq_nonneg b]⟩

end PartialCorrelationBound

section BalancedPartitionPhaseTransition

/-- **Balanced vertex orthogonality (Theorem 2(a) mechanism):**
For any equal-sized `C`-class partition of `n` vertices where each class has cardinality `m` (`n ≥ 2`),
the centered same-category indicator `z` sits strictly in `ker(M_inc)`: `rowSum z i = 0` for every vertex `i`. -/
theorem balanced_indicator_rowSum_zero {n C m : ℕ} (hn : 2 ≤ n)
    (ℓ : Fin n → Fin C)
    (hbal : ∀ c : Fin C, (Finset.univ.filter fun j : Fin n => ℓ j = c).card = m) :
    let p2 : ℝ := ((m : ℝ) - 1) / ((n : ℝ) - 1)
    let z : Fin n → Fin n → ℝ := fun i j =>
      if i = j then 0 else (if ℓ i = ℓ j then (1 : ℝ) else 0) - p2
    (∀ i : Fin n, rowSum z i = 0) ∧ incNormSq z = 0 ∧ edgeSum z = 0 := by
  intro p2 z
  have hn1_ne : ((n : ℝ) - 1) ≠ 0 := by
    have : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith
  have hrow : ∀ i : Fin n, rowSum z i = 0 := by
    intro i
    unfold rowSum
    have hsplit : ∀ j : Fin n,
        z i j = (if j ≠ i ∧ ℓ j = ℓ i then (1 : ℝ) else 0) - (if j ≠ i then p2 else 0) := by
      intro j
      simp only [z]
      by_cases hij : i = j
      · subst hij; simp
      · have hji : j ≠ i := Ne.symm hij
        rw [if_neg hij, if_pos hji]
        by_cases hll : ℓ i = ℓ j
        · rw [if_pos hll, if_pos ⟨hji, hll.symm⟩]
        · have hll' : ¬ (j ≠ i ∧ ℓ j = ℓ i) := fun h => hll h.2.symm
          rw [if_neg hll, if_neg hll']
    simp_rw [hsplit, Finset.sum_sub_distrib]
    have hcard_same : (Finset.univ.filter fun j : Fin n => j ≠ i ∧ ℓ j = ℓ i).card + 1 = m := by
      have hset : (Finset.univ.filter fun j : Fin n => ℓ j = ℓ i) =
          insert i (Finset.univ.filter fun j : Fin n => j ≠ i ∧ ℓ j = ℓ i) := by
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
        by_cases hji : j = i
        · subst hji; simp
        · simp [hji]
      have hnotmem : i ∉ Finset.univ.filter (fun j : Fin n => j ≠ i ∧ ℓ j = ℓ i) := by simp
      have hc := congrArg Finset.card hset
      rw [hbal (ℓ i), Finset.card_insert_of_notMem hnotmem] at hc
      omega
    have hcard_ne : (Finset.univ.filter fun j : Fin n => j ≠ i).card + 1 = n := by
      have hset : (Finset.univ : Finset (Fin n)) =
          insert i (Finset.univ.filter fun j : Fin n => j ≠ i) := by
        ext j
        simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_filter, true_and]
        tauto
      have hnotmem : i ∉ Finset.univ.filter (fun j : Fin n => j ≠ i) := by simp
      have hc := congrArg Finset.card hset
      rw [Finset.card_univ, Fintype.card_fin, Finset.card_insert_of_notMem hnotmem] at hc
      omega
    have hs1 : (∑ j : Fin n, if j ≠ i ∧ ℓ j = ℓ i then (1 : ℝ) else 0) = (m : ℝ) - 1 := by
      rw [Finset.sum_boole]
      have : ((Finset.univ.filter fun j : Fin n => j ≠ i ∧ ℓ j = ℓ i).card : ℝ) + 1 = (m : ℝ) := by
        exact_mod_cast hcard_same
      linarith
    have hs2 : (∑ j : Fin n, if j ≠ i then p2 else 0) = ((n : ℝ) - 1) * p2 := by
      rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const_zero, add_zero, nsmul_eq_mul]
      have hcR : ((Finset.univ.filter fun j : Fin n => j ≠ i).card : ℝ) = (n : ℝ) - 1 := by
        have : ((Finset.univ.filter fun j : Fin n => j ≠ i).card : ℝ) + 1 = (n : ℝ) := by
          exact_mod_cast hcard_ne
        linarith
      rw [hcR]
    rw [hs1, hs2]
    simp only [p2]
    field_simp [hn1_ne]
    ring
  refine ⟨hrow, (incNormSq_eq_zero_iff z).mpr hrow, ?_⟩
  have h2 := sum_rowSum_eq_two_mul_edgeSum z
  simp only [hrow, Finset.sum_const_zero] at h2
  linarith

/-- **Theorem 2(a) (Exact Balanced `C`-Class Partition Identities, eq. (18)):**
For `n = C * m` with `C ≥ 2`, `m ≥ 2` (so `n ≥ 4`), the exact second-order pair covariances
satisfy:
1. `v₁ - v₂ = -(C - 1) m (m - 1) / ((n - 1)(n - 2)(n - 3)) < 0`,
2. `K(n) = (v₀ - 2v₁ + v₂) / (M v₀) = 2 / (n (n - 3))`,
3. `𝔼_π[a²] = K(n) + (2(n - 2)(v₁ - v₂) / (n(n - 1)v₀)) · η = (2 / (n (n - 3))) (1 - η)`. -/
theorem balanced_partition_exact_identities {C m : ℕ} (hC : 2 ≤ C) (hm : 2 ≤ m) (η : ℝ) :
    let n : ℝ := (C : ℝ) * (m : ℝ)
    let M : ℝ := n * (n - 1) / 2
    let S2 : ℝ := n * ((m : ℝ) - 1)
    let S3 : ℝ := n * ((m : ℝ) - 1) * ((m : ℝ) - 2)
    let p2 : ℝ := S2 / (n * (n - 1))
    let p3 : ℝ := S3 / (n * (n - 1) * (n - 2))
    let p22 : ℝ := (S2 ^ 2 - 4 * S3 - 2 * S2) / (n * (n - 1) * (n - 2) * (n - 3))
    let v0 : ℝ := p2 * (1 - p2)
    let v1 : ℝ := p3 - p2 ^ 2
    let v2 : ℝ := p22 - p2 ^ 2
    let K_n : ℝ := (v0 - 2 * v1 + v2) / (M * v0)
    (v1 - v2 = -(((C : ℝ) - 1) * (m : ℝ) * ((m : ℝ) - 1)) / ((n - 1) * (n - 2) * (n - 3))) ∧
    (v1 - v2 < 0) ∧
    (K_n = 2 / (n * (n - 3))) ∧
    (K_n + (2 * (n - 2) * (v1 - v2)) / (n * (n - 1) * v0) * η = (2 / (n * (n - 3))) * (1 - η)) := by
  intro n M S2 S3 p2 p3 p22 v0 v1 v2 K_n
  have hCr : (2 : ℝ) ≤ (C : ℝ) := by exact_mod_cast hC
  have hmr : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hn_eq : n = (C : ℝ) * (m : ℝ) := rfl
  have hn_ge4 : (4 : ℝ) ≤ n := by nlinarith
  have hn_ne : n ≠ 0 := by linarith
  have hn1_ne : n - 1 ≠ 0 := by linarith
  have hn2_ne : n - 2 ≠ 0 := by linarith
  have hn3_ne : n - 3 ≠ 0 := by linarith
  have hC1_pos : (0 : ℝ) < (C : ℝ) - 1 := by linarith
  have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
  have hm1_pos : (0 : ℝ) < (m : ℝ) - 1 := by linarith
  have hC1_ne : (C : ℝ) - 1 ≠ 0 := ne_of_gt hC1_pos
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hm1_ne : (m : ℝ) - 1 ≠ 0 := ne_of_gt hm1_pos
  have hcm_pos : (0 : ℝ) < ((C : ℝ) - 1) * (m : ℝ) * ((m : ℝ) - 1) := by positivity
  have hp2_eq : p2 = ((m : ℝ) - 1) / (n - 1) := by
    simp only [p2, S2]
    field_simp [hn_ne, hn1_ne]
  have hv0_eq : v0 = ((C : ℝ) - 1) * (m : ℝ) * ((m : ℝ) - 1) / (n - 1) ^ 2 := by
    simp only [v0]
    rw [hp2_eq]
    field_simp [hn1_ne]
    rw [hn_eq]
    ring
  have hv0_pos : 0 < v0 := by
    rw [hv0_eq]
    exact div_pos hcm_pos (by positivity)
  have hv0_ne : v0 ≠ 0 := ne_of_gt hv0_pos
  have hp3_eq : p3 = ((m : ℝ) - 1) * ((m : ℝ) - 2) / ((n - 1) * (n - 2)) := by
    simp only [p3, S3]
    field_simp [hn_ne, hn1_ne, hn2_ne]
  have hv1_eq : v1 = -(v0 / (n - 2)) := by
    simp only [v1]
    rw [hp3_eq, hp2_eq, hv0_eq]
    field_simp [hn1_ne, hn2_ne]
    rw [hn_eq]
    ring
  have hgap : v1 - v2 = -(((C : ℝ) - 1) * (m : ℝ) * ((m : ℝ) - 1)) / ((n - 1) * (n - 2) * (n - 3)) := by
    have h12 : v1 - v2 = p3 - p22 := by simp only [v1, v2]; ring
    rw [h12, hp3_eq]
    simp only [p22, S2, S3]
    field_simp [hn_ne, hn1_ne, hn2_ne, hn3_ne]
    rw [hn_eq]
    ring
  have hgap_neg : v1 - v2 < 0 := by
    rw [hgap]
    have hden : 0 < (n - 1) * (n - 2) * (n - 3) := by nlinarith
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hcm_pos) hden
  have hv2_eq : v2 = 2 * v0 / ((n - 2) * (n - 3)) := by
    have hv2_from : v2 = v1 - (v1 - v2) := by ring
    rw [hv2_from, hgap, hv1_eq, hv0_eq]
    field_simp [hn1_ne, hn2_ne, hn3_ne]
    ring
  have hK : K_n = 2 / (n * (n - 3)) := by
    simp only [K_n, M]
    rw [hv1_eq, hv2_eq]
    field_simp [hn_ne, hn1_ne, hn2_ne, hn3_ne, hv0_ne]
    ring
  have hslope : (2 * (n - 2) * (v1 - v2)) / (n * (n - 1) * v0) = -(2 / (n * (n - 3))) := by
    rw [hgap, hv0_eq]
    field_simp [hn_ne, hn1_ne, hn2_ne, hn3_ne, hC1_ne, hm_ne, hm1_ne]
  refine ⟨hgap, hgap_neg, hK, ?_⟩
  rw [hK, hslope]
  ring

/-- **Theorem 2(a) (General `v₁ ≤ v₂` Uniform `O(n⁻²)` Ceiling):**
For any partition with `n ≥ 4`, `v₀ > 0`, `|v₁| ≤ v₀`, `|v₂| ≤ v₀`, and `v₁ ≤ v₂`:
1. `K(n) ≤ 8 / (n (n - 1))`,
2. For any `η ≥ 0`, `K(n) + (2(n - 2)(v₁ - v₂) / (n(n - 1)v₀)) · η ≤ K(n)`,
3. Whenever `Ea2 ≤ K(n)` and `Eb2 ≤ K(n)`, `(3/2)(Ea2 + Eb2) ≤ 3 K(n)`. -/
theorem general_balanced_ceiling {n : ℕ} (hn : 4 ≤ n) {v0 v1 v2 η Ea2 Eb2 : ℝ}
    (hv0 : 0 < v0) (hv1 : |v1| ≤ v0) (hv2 : |v2| ≤ v0) (hgap : v1 ≤ v2)
    (hη : 0 ≤ η) (hEa : Ea2 ≤ (v0 - 2 * v1 + v2) / (((n : ℝ) * ((n : ℝ) - 1) / 2) * v0))
    (hEb : Eb2 ≤ (v0 - 2 * v1 + v2) / (((n : ℝ) * ((n : ℝ) - 1) / 2) * v0)) :
    let M : ℝ := (n : ℝ) * ((n : ℝ) - 1) / 2
    let K_n : ℝ := (v0 - 2 * v1 + v2) / (M * v0)
    K_n ≤ 8 / ((n : ℝ) * ((n : ℝ) - 1)) ∧
    K_n + (2 * ((n : ℝ) - 2) * (v1 - v2)) / ((n : ℝ) * ((n : ℝ) - 1) * v0) * η ≤ K_n ∧
    (3 / 2 : ℝ) * (Ea2 + Eb2) ≤ 3 * K_n := by
  intro M K_n
  have hnr : (4 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hnn1_pos : (0 : ℝ) < (n : ℝ) * ((n : ℝ) - 1) := by nlinarith
  have hM_pos : 0 < M := by show 0 < (n : ℝ) * ((n : ℝ) - 1) / 2; linarith
  have hMv0_pos : 0 < M * v0 := mul_pos hM_pos hv0
  have hnum_le : v0 - 2 * v1 + v2 ≤ 4 * v0 := by
    have h1 := (abs_le.mp hv1).1
    have h2 := (abs_le.mp hv2).2
    linarith
  have hK_le : K_n ≤ 8 / ((n : ℝ) * ((n : ℝ) - 1)) := by
    have hstep : K_n ≤ (4 * v0) / (M * v0) :=
      div_le_div_of_nonneg_right hnum_le (le_of_lt hMv0_pos)
    have hsimp : (4 * v0) / (M * v0) = 8 / ((n : ℝ) * ((n : ℝ) - 1)) := by
      show (4 * v0) / (((n : ℝ) * ((n : ℝ) - 1) / 2) * v0) = 8 / ((n : ℝ) * ((n : ℝ) - 1))
      field_simp [ne_of_gt hv0, ne_of_gt hnn1_pos]
      ring
    linarith
  have hterm_nonpos : (2 * ((n : ℝ) - 2) * (v1 - v2)) / ((n : ℝ) * ((n : ℝ) - 1) * v0) * η ≤ 0 := by
    have hden_pos : 0 < (n : ℝ) * ((n : ℝ) - 1) * v0 := mul_pos hnn1_pos hv0
    have hnum_nonpos : 2 * ((n : ℝ) - 2) * (v1 - v2) ≤ 0 := by nlinarith
    have hdiv_nonpos : (2 * ((n : ℝ) - 2) * (v1 - v2)) / ((n : ℝ) * ((n : ℝ) - 1) * v0) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hnum_nonpos (le_of_lt hden_pos)
    exact mul_nonpos_of_nonpos_of_nonneg hdiv_nonpos hη
  refine ⟨hK_le, by linarith, by linarith⟩

end BalancedPartitionPhaseTransition

end

end GenesisFormal.FiniteRSA

# PC-1 Proof-Carrying Constructor Ledger

> **Gate status:** `PARTIAL` — Stage 2 (`Z` construction) and the sealed `n = 256` real confirmation cohort remain gated pending closure of the remaining finite-sample obligations and external review.  
> **Method boundary:** Deterministic theory-only derivations, symbolic/finite linear algebra, and exact rational/directed-interval audits. Zero scientific simulations, zero random seeds, zero parameter search, and no real confirmation runs.

## Why PC-1 exists

Before constructing a joint representation $Z$ from real sources or touching the sealed confirmation cohort, Genesis requires a **Proof-Carrying Constructor (PC-1)** on controlled mathematical source families: exact finite-sample certificates showing that the declared qualification strata (`FULL`, `GLOBAL_PARTIAL`, `LOCAL_PARTIAL`) are logically non-contradictory and achievable at the frozen finite sample sizes $n \in \{256, 512, 768\}$ under the real Gate-1 estimators (including cross-fitted centering, exact Jaccard neighborhood overlap against permutation nulls, residualized global rank, spectral effective rank, and bidirectional ridge reconstruction).

A central discipline of this ledger is **recording failed proof routes explicitly**: when a concentration inequality or bounding strategy is proved vacuous or structurally insufficient, it is frozen as a named obstruction rather than silently abandoned or tuned around.

---

## Stratum mechanisms established at population level

| Stratum | Mechanism | Population result established | Remaining finite-sample load-bearing step |
|---|---|---|---|
| **`FULL` (F1)** | Angular isometry + independent radial amplitudes | Identical population cosine geometry; full entropy rank $d$; bidirectional population $R^2 = e^{-2\sigma^2} < 0.85$ on an open parameter interval | Finite cross-Gram outer cover beyond $32.67\%$ mass, nonlinear rank transfer, and fractional Jaccard replacement tail |
| **`GLOBAL_PARTIAL` (G1)** | Independent local shields + shared cross-shield ordering | Structurally separates local candidate sets from global pair ordering; non-redundancy holds on an open small-shared-coordinate region | Exact residualized-Spearman lower bound, nonlinear null-median bound, width/sample-size closure |
| **`LOCAL_PARTIAL` (L1)** | Common local charts + independent coarse gluing + independent radii | Ideal local neighbor identity with a norm channel defeating patch-center interpolation; audited frontier reaches $n=768$ score $0.18349$ ($0.18428$ design-only, gap $0.000882$) | Coordinated multi-block or non-additive shared-incidence / source-asymmetric construction; finite Jaccard & source-stratum bounds |

---

## Obligation ledger (FULL F1 finite-sample derivation)

Extracted from the internal `PC1_FULL_F1_EXACT_DERIVATION.md` (`11,140` lines, Section 10 Obligation Ledger) and the macro program board.

### Closed and proved components

| Component | State | Summary of established result |
|---|---|---|
| **Cross-fitted representation** | `PROVED` | Exact fold-specific centered/normalized representation form (Sec. 2). |
| **Deterministic centering perturbation** | `PROVED` | Exact perturbation bounds under fold-wise sample centering (Sec. 3). |
| **Aggregate category-null (arbitrary fixed graphs)** | `PROVED (CONSERVATIVE)` | Exact conditional category-null certificate via intersection-level factorial-moment tails (Sec. 5). |
| **Fractional overlap → observed Jaccard** | `PROVED DETERMINISTICALLY` | Exact replacement-count bridge from fractional overlap to nonlinear Jaccard $s/(2k-s)$ (Sec. 8). |
| **Entropy effective rank (all three F1 sizes)** | `PROVED ON OPEN CELL` | Both sources exceed threshold $5$ jointly at $n \in \{256, 768\}$ with probability $> 0.8214$ uniformly for $d \ge 29,\, 0.12 < s < 0.13$, and jointly across all three sizes $n \in \{256, 512, 768\}$ with probability $> 0.7535$ (Sec. 9.4). |
| **Bidirectional ridge reconstruction ($d=768$)** | `PROVED AT BOTH SUPPORT SIZES` | Exploits the frozen ridge training-target span without fold or direction independence: at $n=256$, a failing fold forces a $\operatorname{Beta}(149, 107)$ projection below $0.15$, giving 6-fold median failure $\le 4.265 \times 10^{-55}$ uniformly on $512 \le d \le 768$; at $n=768$, exact $\operatorname{Beta}(64, 320)$ moments with rationally directed Cantelli bound median failure by $0.04405506$ on $s < 0.13$ (Sec. 9.84–9.85). |
| **Outer-fold & source-stratum Kendall budgets** | `BUDGETS PROVED` | Exact balanced fold and retained-stratum positivity budgets coupled without assuming fold independence (Sec. 9.6). |
| **First-order overlap, small-incidence dominance & zero-gap average** | `PROVED` | Closed standalone outside-row kernels, uniform analytic closure of complete first-order overlap, exact disjoint endpoint covariance, small-incidence dominance, and directed rolewise common-reference zero-gap certificate (Sec. 9.50–9.78). |
| **Cross-Gram discrete role quotient & Fourier outer refinement** | `ACTIVE / PARTIALLY CLOSED` | Exact quotient across $265$ symmetry-invariant roles and $1,711$ relative states ($15,399$ cells); conditional-mean Taylor enclosures reduce max per-role widths to $2.20\%\text{–}2.59\%$ of range bounds and pass all $1,060$ directed/floating containment audits; frequency action directed through $t=3005$. Probability-prioritized outer cover reaches $32.6728\%$ mass (`0.3267277739`) and cuts worst coarse-parent upper bound by $80.9975\%$ (Sec. 9.86–9.92; receipt SHA-256 `f7416b0a...`). |

---

## Formally frozen proof-route obstructions

Each route below was analytically proved vacuous or insufficient and permanently retired so effort does not cycle through dead ends:

1. **Uniform perfect-graph route (`Sec. 4, 6, 7`):** Perfect-neighbor preservation is sufficient for Gate-1 local survival, but the uniform finite-sample event has vacuous probability at target dimensions; replaced by the deterministic fractional-overlap replacement bridge.
2. **Fixed-cutoff / square-root / fourth-moment contamination splits (`Sec. 8.8, 8.11`):** Both naive fixed-cutoff local assemblies fail to retain dimensional concentration; replaced by exact dual-threshold/collision bases and skeleton-centered fourth-moment envelopes.
3. **Unconditional, separable, and unsigned general-matrix contractions (`Sec. 9.66, 9.71, 9.80, 9.86–9.88`):** Proved that an unconditional deterministic contraction matrix cannot exist, retired pointwise endpoint-law Cauchy and separable Gaussian-correction shortcuts, retired the unsigned general-matrix continuation and natural leave-six-out diagonal/fixed-sign frame, and stopped the unsigned degree-five endpoint envelope at $1.000294886\times$ capacity — pivoting to the signed fourth/fifth tensor contraction + degree-six remainder inside the paired cross-Gram decomposition.
4. **Dimension-blind scalar reconstruction tails (`Sec. 9.14–9.22`):** Cantelli and fourth-central-moment fold-count assemblies on scalar bounds were proved insufficient; replaced at $d=768$ by exact training-span Beta projections.

---

## Remaining load-bearing obligations

1. **Global cross-Gram completion:** Extend the probability-prioritized complementary outer cover beyond $32.67\%$ mass, close the remaining explicit frequency sum/tail, prove the Haar cross-Gram perturbation bound, and complete five-endpoint aggregation and nonlinear rank transfer.
2. **Local fractional replacement tail:** Close uniform dual-threshold / collision-envelope bounds on one open $(d, s)$ cell and feed the surviving count bound into the factorial-moment null certificate.
3. **Coupling, G1/L1 closure, and external review:** Couple all F1 events once the numerical operating-probability level is frozen, close or falsify G1/L1 finite obligations, and run independent external adversarial review before authorizing Gate 1F, real confirmation, or Stage 2 (`Z`).

---

## Connection to the runnable package

This public repository ships three self-contained, executable pieces of the wider research program:
- **Source correspondence** (`src/genesis_core/analysis.py`, `readout_discovery.py`, `readout_matched.py`),
- **Exact finite-sample coupling removal and covariance restoration** (`src/genesis_core/intervention.py`, `charts.py`), and
- **Uniform rational ideal-marginal entropy bounds** (`src/genesis_core/entropy.py`, `intervals.py`, `qualification.py`).

See [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) for the packaged derivations and runnable commands, and [REPRESENTATION_LOSS_AND_GOODHART.md](REPRESENTATION_LOSS_AND_GOODHART.md) for the conceptual synthesis connecting construction constraints to downstream operational utility.

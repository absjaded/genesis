# Case Study 1: Static Passive Perception Audit (`THINGS-fMRI`)

**Author:** Hansel Njago (`hansel@aaether.me` · `aaether.me`)  
**Repository:** `github.com/absjaded/genesis`

---

## Abstract

If biological and artificial intelligence are ever going to genuinely couple, verify each other, or expand cognitive capacity — beyond indirect, low-bandwidth behavioral interfaces — the core bottleneck is verifiable representational compatibility across substrates. As **Case Study 1** in Genesis, this technical note audits whether passive brain–vision alignment and cross-source disagreement survive strict matched-capacity and second-vision-model controls on static human fMRI (`THINGS-fMRI`). Built in `genesis_core`, a closed-form linear-algebra codebase that trains no neural networks, the note establishes the foundational auditing toolkit and reports a clean negative result on static object viewing.

Before evaluating any joint constructor, three foundational audits verify that paired brain and vision representations actually carry recoverable shared identity, can be debiased without distorting their covariance structure, and do not collapse into a few degenerate dimensions.

We then test a simple, unsupervised disagreement baseline (`Z_Tension`, now frozen as a reproducible reference baseline) that splits a fixed number of output dimensions evenly between agreement and disagreement. On four synthetic worlds where the ground truth is known, the baseline behaves as designed: it wins outright when the target depends on cross-source disagreement, beats pure consensus on brain-unique targets, and loses when consensus or a second vision model is already enough. On real human `THINGS-fMRI`, however, preserving disagreement does not beat simpler consensus methods—and every brain–vision combination trails pairing two frozen vision models with no brain data at all. The auditing routines, leakage checks, and dataset-agnostic `audit-pair` CLI are open and self-contained so others can inspect every control or run the same negative-control tests on new biological and artificial substrates.

---

## 1. Introduction

Both NeuroAI and AI interpretability rely heavily on passive readouts and asymptotic similarity metrics that can fail silently under finite samples, hubness, and unmodeled confounds. Human neural datasets are also orders of magnitude smaller than modern computer-vision benchmarks, making it easy to confuse shared task semantics or second-backbone redundancy with genuine cross-substrate signal. **Case Study 1** tests whether static paired recordings (`THINGS-fMRI` with frozen `DINOv2`, `OpenCLIP`, and `SigLIP`; Oquab et al., 2024; Cherti et al., 2023; Zhai et al., 2023) survive matched-capacity and second-vision-model controls—including testing whether retaining *cross-source disagreement* inside a single representation adds anything over consensus.

Working at finite neural sample sizes introduces a prerequisite problem before any alignment or fusion test can be trusted: mismatched coordinate geometries can hide recoverable signal, finite-sample noise creates accidental linear coupling, and standard floating-point spectral estimates can distort effective dimensionality. Meanwhile, standard alignment metrics (linear CKA, CCA, RDM Spearman) summarize how strongly two representations *agree*, leaving open whether explicitly preserving disagreement inside a matched-capacity representation survives strict controls.

No neural networks are trained anywhere in this codebase. Every biological and vision model serves strictly as a frozen feature extractor, and every audit, representation constructor, and downstream readout uses closed-form linear algebra (regularized CCA, ridge regression, and PCA/SVD). The note proceeds in three stages:

1. **Source prerequisites (`genesis_core`):** Verify linear stimulus recovery across mismatched geometries, confound removal without covariance distortion, and exact rational lower bounds on effective rank.
2. **Synthetic calibration (`genesis_core.joint_probe`):** Test the audited matched-capacity disagreement baseline (`Z_Tension`, frozen) across four known-truth synthetic worlds to verify where preserving disagreement helps and where it pays a cost.
3. **Human fMRI audit (`THINGS-fMRI`):** Run the exact same unsupervised control suite on recorded human brain activity (Hebart et al., 2023) against single-source, consensus, mechanism-null, and zero-brain dual-vision controls.

---

## 2. Results

### 2.1 Verifying the individual sources first

Before combining two sources, `genesis_core` checks whether paired features from `TRIBE` v2 model-predicted cortical responses (d'Ascoli et al., 2026) and frozen `DINOv2` embeddings (Oquab et al., 2024) pass three basic sanity checks (exact derivations and protocol counts in Section 4.1):

- **Cross-backbone stimulus retrieval:** Can a linear map recover which image was shown from predicted cortical activity alone, even though `TRIBE` v2 is built on `V-JEPA-2-Giant` (Assran et al., 2025) rather than `DINOv2`? Yes: using sample-space ridge regression with training-only standardization, held-out Top-1 retrieval among 16 same-origin candidates reaches **95.57%** (`python -m genesis_core records`).
- **Confound removal without covariance distortion:** In finite samples, even truly independent variables show accidental linear correlation. Projecting out control variables removes that coupling, and a right-side whitening-and-recoloring step restores the original covariance to machine precision while keeping exact orthogonality to the controls. Across regenerated cohorts, this cuts full-source agreement standard deviation by **37.4% / 42.9%** (`python -m genesis_core construction`).
- **Non-collapsed effective dimensionality:** Sample centering and floating-point rounding can distort singular-value spectra. Evaluated in exact rational arithmetic with zero floating-point slack, strict lower bounds on expected effective rank reach at least **5.23** for brain-derived features and **24.1** for vision-model features (`python -m genesis_core qualification`).

With recoverability, debiasing, and non-collapsed rank established, the next step tests whether keeping cross-source disagreement inside a shared representation helps downstream prediction.

### 2.2 Calibrating the joint probe on synthetic worlds

Comparing a combined representation against a single source is easy to confound with degrees of freedom: concatenating thousands of brain voxels with hundreds of vision features simply gives a downstream linear regression more columns to fit. To keep every comparison strictly fair, every method in `genesis_core.joint_probe` is unsupervised (zero access to downstream targets) and must compress its output into the exact same fixed number of dimensions. Each representation is scored by the same held-out linear ridge readout, summarized across dimension budgets by the normalized area under the log-capacity curve (AUCC; Section 4.2).

The candidate probe (`Z_Tension`) splits its dimension budget evenly between a consensus half (regularized CCA) and a disagreement half (PCA over four scale-normalized divergence signals; Section 4.2). We first ran the full control suite across four synthetic worlds where the true relationship between the two sources and the target is known by construction (Section 4.3):

| Synthetic calibration world | `N_only` | `M1_only` | `Consensus_CCA` | `Concat_NM1` | `SecondMachine` | `Z_Shuffled` | `Z_LocalGate` | **`Z_Tension`** | Key comparison (`Z_Tension`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Consensus-only null** | 0.3303 | 0.3171 | **0.7445** | 0.2726 | 0.2679 | 0.5899 | 0.7443 | 0.6111 | -0.1334 vs. `Consensus_CCA` ($p = 1.00$) |
| **Brain-unique signal** | **0.7428** | 0.1625 | 0.6148 | 0.7190 | 0.2546 | 0.4600 | 0.6174 | 0.7167 | +0.1019 vs. `CCA`, +0.4621 vs. `2ndMach` ($p = 0.00$) |
| **Disagreement interaction** | 0.4137 | 0.4283 | 0.3871 | 0.5599 | 0.4329 | 0.2709 | 0.3886 | **0.6777** | +0.1178 vs. `Concat`, +0.2906 vs. `CCA` ($p = 0.00$) |
| **Second-vision confound** | 0.0910 | 0.2891 | 0.2847 | 0.2856 | **0.7516** | 0.2322 | 0.2847 | 0.2447 | -0.5069 vs. `SecondMachine_M1M2` ($p = 1.00$) |

The synthetic suite cleanly separates all four regimes:

- **When consensus or a second vision model is already enough:** `Z_Tension` pays an expected budget penalty for spending half its dimensions on disagreement, losing to `Consensus_CCA` on the consensus-only null and to `SecondMachine_M1M2` on the second-vision confound.
- **When the target is brain-unique:** Brain-only PCA and concatenation slightly edge out `Z_Tension`, though `Z_Tension` still beats consensus CCA and the two-vision-model control by a wide margin.
- **When the target depends on cross-source disagreement:** `Z_Tension` wins outright against every baseline and null control.

### 2.3 Testing on recorded human `THINGS-fMRI`

Section 2.1 used model-predicted cortical responses (`TRIBE` v2), which are convenient for controlled checks but are not direct biological recordings. To test the joint probe on real brain activity, we evaluate on `THINGS-data` (Hebart et al., 2023): 8,740 natural object images across 720 everyday concepts viewed by 3 human participants during fMRI scanning.

Each participant's ventral visual cortex voxels are paired with frozen `DINOv2` embeddings, and the entire pipeline is repeated on early visual cortex as an anatomical control tuned to low-level visual edges rather than object semantics. Downstream targets are the 66-dimensional `SPoSE` human object-similarity dimensions (Hebart et al., 2020; Hebart et al., 2023), scored via 5-fold concept-disjoint cross-validation, out-of-distribution generalization on 100 held-out images, and human behavioral odd-one-out triplets. Alongside single-source baselines, CCA, concatenation, and mechanism nulls, the benchmark includes averaged cosine kernel PCA (`Consensus_Barycenter`) and a zero-brain control combining `DINOv2` with language-aligned `OpenCLIP` + `SigLIP` embeddings (`SecondMachine_M1M2`; full details in Section 4.3):

| Model | Ventral 5-fold AUCC | Ventral $R^2$ @ 128 | Ventral RDM @ 128 | Triplet acc. @ 128 | OOD $R^2$ @ 128 | Early cortex AUCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `N_only` (fMRI alone) | 0.2399 | 0.2461 | 0.6518 | 0.5561 | 0.2158 | 0.0718 |
| `M1_only` (`DINOv2` alone) | 0.2581 | 0.4177 | 0.6048 | 0.5958 | 0.5052 | 0.2581 |
| `Consensus_CCA` | 0.3146 | 0.4181 | 0.7530 | 0.6110 | 0.4806 | 0.2385 |
| `Consensus_Barycenter` | 0.3287 | 0.4900 | 0.7613 | 0.6033 | 0.4287 | 0.2694 |
| `Concat_NM1` | 0.2939 | 0.4353 | 0.7186 | 0.6124 | 0.5365 | 0.2590 |
| `Z_LocalGate_Null` | 0.3152 | 0.4186 | 0.7520 | 0.6089 | 0.4858 | 0.2382 |
| `Z_Tension_Shuffled` | 0.2537 | 0.3568 | 0.7123 | 0.5993 | 0.4312 | 0.1846 |
| **`Z_Tension`** | 0.2808 | 0.4046 | 0.7167 | 0.5977 | 0.4716 | 0.2197 |
| **`SecondMachine_M1M2`** | **0.4595** | **0.6390** | **0.8381** | **0.6415** | **0.6781** | **0.4595** |

Three clear findings emerge from the human fMRI benchmark:

- **Disagreement features beat single sources and the shuffled null, but only in ventral cortex.** In ventral visual cortex, `Z_Tension` beats fMRI alone, `DINOv2` alone, and its row-shuffled disagreement null on 5-fold AUCC (all $p = 0.0000$), though `DINOv2` alone still edges it out at 128 dimensions on 5-fold and out-of-distribution $R^2$. Moving to early visual cortex collapses fMRI-only performance and pulls `Z_Tension` below `DINOv2` alone, confirming that the ventral gain reflects object-level structure rather than low-level visual edges.
- **Simpler consensus methods beat `Z_Tension` across the board.** Averaged cosine kernel PCA (`Consensus_Barycenter`), local density gating (`Z_LocalGate_Null`), regularized CCA (`Consensus_CCA`), and Frobenius-balanced concatenation (`Concat_NM1`) all outperform `Z_Tension`.
- **Two vision models with zero brain data win by a wide margin.** `SecondMachine_M1M2` (`DINOv2` + `OpenCLIP`/`SigLIP`) leads every brain-paired method on every metric—including out-of-distribution $R^2$ and human behavioral triplets ($p = 1.00$ for `Z_Tension` beating it).

What this negative result rules out is narrow and specific: an unsupervised 50/50 linear PCA disagreement split with linear ridge readouts does not beat consensus on static 720-concept `THINGS` object-similarity targets. It leaves the retrieval, debiasing, and effective-rank results of Section 2.1 intact, and leaves open whether disagreement features help on dynamic tasks, distribution shifts, or cleaner neural recordings where language-aligned vision models do not already cover the target.

---

## 3. Discussion & Next Steps

### Why the 50/50 linear probe lost on static `THINGS-fMRI`

Two mechanisms likely explain this pattern, though neither was isolated with a separate ablation here:

1. **Language-aligned target overlap:** The 66-dimensional `SPoSE` object-similarity space already aligns closely with language-supervised vision encoders (`OpenCLIP` / `SigLIP`), giving a second vision backbone a far higher signal-to-noise ratio than single-trial fMRI—a confound that single-source baselines alone would hide.
2. **Noise-dominated disagreement PCA:** When static object targets do not depend on cross-source disagreement, dedicating half of a tight dimension budget to leading PCA components of raw fMRI residuals likely fills that half with high-variance physiological noise instead of predictive signal.

### Next steps

1. **Reuse the harness or audit arbitrary paired representations:** The codebase is open and self-contained so anyone can plug in new paired feature matrices, replace the 50/50 linear PCA constructor with a stronger joint method, or run the full matched-capacity control suite and leakage checks directly via the dataset-agnostic `audit-pair` CLI on any paired feature and target files (`.npy`, `.csv`, or `.tsv`) without neuroimaging data:
   ```sh
   python -m genesis_core audit-pair --a family_a.npy --b family_b.npy --y targets.npy --out receipt.json
   ```
2. **Formalize finite-sample rank-correlation inference:** A companion manuscript on exact finite-sample bias (Motif-ANOVA) and category-adjustment phase transitions for pairwise rank correlation (RSA and Mantel tests) is in preparation to separate genuine structural similarity from finite-sample graph coupling.
3. **Move beyond passive static object-similarity targets:** Recent multimodal cortical encoding results (`TRIBE` v2; d'Ascoli et al., 2026) indicate that cross-modal interaction gains peak in association cortex (temporo-parietal-occipital junction and prefrontal cortex) under dynamic audiovisual and language streams rather than in visual cortex on static images, while passive viewing still omits active behavior. Testing on dynamic multimodal streams, distribution shifts, or larger open-weight model sweeps targets the regime where cross-source disagreement is more likely to carry predictive load.

---

## 4. Methods

### 4.1 Source-auditing derivations and protocols (`genesis_core`)

**Dual ridge retrieval.** Given `TRIBE` v2 predicted cortical features $N \in \mathbb{R}^{n \times d_N}$ and frozen `DINOv2` embeddings $M \in \mathbb{R}^{n \times d_M}$ with $d_N \gg n$, primal ridge regression requires inverting the $d_N \times d_N$ covariance $N^\top N$. In dual (sample-space) form, the same estimator inverts the $n \times n$ sample similarity matrix $K$ instead: each held-out query $N_q$ is compared against training cortical responses $N$ to weight the training vision embeddings $M$ into a prediction $\widehat{M}_q$. Dividing by $d_N$ normalizes the scale of $K$ so the ridge penalty $\alpha$ does not drift with feature dimension:

$$
K = \frac{N N^\top}{d_N}, \qquad \widehat{M}_q = \frac{N_q N^\top}{d_N}(K + \alpha I)^{-1} M.
$$

Standardization and inner penalty selection are fit on training data only. Held-out retrieval is evaluated across 768 queries ranked against 16 candidates from the same dataset-origin group (COCO, ImageNet, or Scene; distractors may include training images). A separate matched-64-image protocol reproduces all 330 saved fold-level summary comparisons across 88 folds.

**Simultaneous debiasing and covariance restoration.** Projecting centered control variables $Q$ out of a feature matrix $S$ via least squares produces residuals $R$ satisfying $Q^\top R = 0$, but distorts the sample covariance from the target $D$ into $C$. Right-multiplying $R$ by $C^{-1/2}$ whitens $C$ to the identity matrix $I$, and right-multiplying by $D^{1/2}$ recolors $I$ back to exact covariance $D$:

$$
R = S - Q\arg\min_B \|S - QB\|_F^2, \qquad C = \frac{R^\top R}{n - 1}, \qquad \widetilde{S} = R C^{-1/2} D^{1/2}.
$$

Because whitening and recoloring act on the right, orthogonality to $Q$ is preserved identically: $Q^\top \widetilde{S} = (Q^\top R) C^{-1/2} D^{1/2} = 0$, while $\frac{1}{n - 1}\widetilde{S}^\top \widetilde{S} = D$ holds to machine precision. To prevent numerical instability when inverting eigenvalues in $C^{-1/2}$, inputs with relative eigenvalue ratio $\le 10^{-12}$ are rejected. Variance reduction (37.4% / 42.9%) is measured across 16 regenerated cohorts with $n \in \{512, 768\}$.

**Exact rational dimensionality bounds.** Lower bounds on expected effective rank across the certified perturbation grid ($n = 4,096$) are evaluated in exact rational arithmetic (`fractions.Fraction`), accounting for sample centering, random trace normalization, and small-weight cutoffs without floating-point slack. Saved SVD center executions independently verify all 768 singular values against supplied interval enclosures, with a tightest relative error of $\approx 2.34 \times 10^{-9}$ against a $6.10 \times 10^{-5}$ tolerance.

### 4.2 Bounded-capacity contract and `Z_Tension` construction (`genesis_core.joint_probe`)

Every constructor implements an unsupervised `fit(N_tr, M1_tr, M2_tr?)` / `transform(...)` contract with zero access to downstream targets $Y$ and exact output shape $(n, c)$ at each dimension budget $c$. Downstream evaluation fits a closed-form linear ridge readout from the $(n, c)$ representation to $Y$, selecting the regularization penalty via inner leave-one-out cross-validation (LOOCV) on training folds only. Held-out $R^2$ across budgets is summarized by the normalized area under the $\log_2(c)$ curve ($\mathrm{AUCC}$).

For any paired sources $(A, B)$, `Z_Tension` splits the dimension budget $c$ evenly (50/50) into a shared consensus block $G$ and a cross-source disagreement block $T$, outputting $Z = [G, T] \in \mathbb{R}^{n \times c}$:

- **Consensus half ($G$, $c/2$ dims):** Regularized CCA aligns $A$ and $B$ into matched canonical coordinates $U_A, U_B$ and averages them: $G = \tfrac{1}{2}(U_A + U_B)$.
- **Disagreement half ($T$, $c/2$ dims):** Four divergence blocks are constructed:
  1. $U_A - U_B$, capturing aligned global directions where $A$ and $B$ disagree on specific stimuli;
  2. $R_A = A - \mathrm{ridge}(B \to A)$, capturing linear structure unique to $A$ that $B$ cannot predict;
  3. $R_B = B - \mathrm{ridge}(A \to B)$, capturing linear structure unique to $B$ that $A$ cannot predict;
  4. $d_A(x, \text{anchors}) - d_B(x, \text{anchors})$, comparing each sample's distances to a fixed training anchor set in $A$ versus $B$ to capture local neighborhood disagreement missed by global linear residuals.

Each block is normalized by its leading singular value to equalize numerical scales before horizontal stacking and PCA compression to $c/2$ dimensions.

### 4.3 Control suite, synthetic worlds, and `THINGS-fMRI` protocol

Every control outputs the same $(n, c)$ shape at every budget $c$:

- **Single-source baselines:** `N_only` and `M1_only` take plain PCA of one source alone.
- **Consensus and naive fusion:** `Consensus_CCA` uses regularized CCA consensus alone; `Consensus_Barycenter` runs kernel PCA on the averaged cosine similarity matrix $\tfrac{1}{2}(K_A + K_B)$; `Z_G_only` ablates $T$ from `Z_Tension`; `Concat_NM1` applies Frobenius-balanced concatenation followed by PCA.
- **Mechanism nulls:** `Z_Tension_Shuffled` randomly permutes rows of $T$ to test whether $T$ carries stimulus-aligned signal beyond extra dimensions. `Z_LocalGate_Null` computes a soft per-sample switch $w(x)\cdot U_A(x) + (1 - w(x))\cdot U_B(x)$ weighted by each source's local $k$-NN cosine density, testing whether local source selection suffices without disagreement features.
- **Dual-vision controls:** `SecondMachine_M1M2` and `Z_Tension_M1M2` replace brain-derived features entirely with a second language-aligned vision source (`OpenCLIP` + `SigLIP`).

**Synthetic calibration worlds.** Evaluated across 5 seeds and dimension budgets $c \in \{2, 4, 8, 16, 32, 64\}$, the four worlds vary how $Y$ is generated from latent factors: (1) **consensus-only null**, where $Y$ depends only on the shared factor; (2) **brain-unique signal**, where $Y$ depends on structure in $N$ absent from $M_1$ (`Z_Tension` best $R^2 = 0.9786$); (3) **disagreement interaction**, where $Y$ depends on divergence between $N$ and $M_1$ that averaging cancels (`Z_Tension` best $R^2 = 0.9875$); and (4) **second-vision confound**, where $Y$ is driven by a second vision source $M_2$ absent from noisy $N$.

**`THINGS-fMRI` dataset details.** The dataset comprises 8,640 training images and 100 repeated out-of-distribution test images across 720 object concepts viewed by 3 human participants. Ventral visual cortex ROIs contain 6,874, 6,012, and 5,065 voxels per participant; early visual cortex control ROIs contain 2,585, 2,922, and 2,162 voxels. Behavioral alignment is evaluated on 272,581 human odd-one-out triplets (31,394 val/test).

### 4.4 Leakage checks and receipts

To guard against target leakage and silent budget violations, automated checks verify that permuting the rows of $Y$ drops held-out $R^2$ below 0.05 across every constructor, while a deliberately target-peeking baseline triggers a failure above 0.90. Any constructor returning the wrong column count ($c + 1$) or non-finite values raises `ValueError`. Each run writes a JSON receipt with its random seed and git commit hash alongside package-level SHA-256 verification (`verify.py`).

---

## References

- Assran, M., Bardes, A., Fan, D., Garrido, Q., Howes, R., Muckley, M., et al. (2025). V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. *arXiv:2506.09985*.
- Cherti, M., Beaumont, R., Wightman, R., Wortsman, M., Ilharco, G., Gordon, C., Schuhmann, C., Schmidt, L., & Jitsev, J. (2023). Reproducible scaling laws for contrastive language-image learning. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.
- d'Ascoli, S., Rapin, J., Benchetrit, Y., Brooks, T., Begany, K., Raugel, J., Banville, H., & King, J.-R. (2026). A foundation model of vision, audition, and language for in-silico neuroscience. *arXiv:2605.04326*.
- Hebart, M. N., Zheng, C. Y., Pereira, F., & Baker, C. I. (2020). Revealing the multidimensional mental representations of natural objects underlying human similarity judgements. *Nature Human Behaviour*, 4(11), 1173–1185.
- Hebart, M. N., Contier, O., Teichmann, L., Rockter, A. H., Zheng, C. Y., Kidder, A., Corriveau, A., Vaziri-Pashkam, M., & Baker, C. I. (2023). THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in human brain and behavior. *eLife*, 12, e82580.
- Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research (TMLR)*.
- Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*.

---

**Note on AI assistance.** Parts of the code, verification scripts, and drafts of this note were developed in collaboration with AI coding agents. All design choices, empirical checks, and claims are my responsibility.

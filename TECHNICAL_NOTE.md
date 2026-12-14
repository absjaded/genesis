# Genesis: Auditing Brain–Vision Representations and Testing Cross-Source Disagreement

**Author:** Hansel Njago (`hansel@aaether.me` · `aaether.me`)  
**Repository:** `github.com/absjaded/genesis`

---

## Abstract

Human neural data is expensive to collect, so I wanted to know whether pairing it with frozen vision models gets more out of it — particularly by keeping where the two disagree. Built in `genesis_core`, a closed-form linear-algebra codebase that trains no neural networks, this first attempt did not beat keeping only what the two agree on when tested on real fMRI with static object images.

Three core audits first check `TRIBE` v2 model-predicted cortical responses against frozen `DINOv2` embeddings: `95.57%` Top-1 cross-backbone retrieval among `16` candidates, simultaneous confound removal with exact covariance restoration (agreement standard deviation down `37.4%` / `42.9%`), and exact rational lower bounds on expected effective rank of `5.23` (brain) and `24.1` (vision).

A first bounded-capacity joint probe (`Z_Tension`) then splits a fixed dimension budget $c$ evenly between agreement and disagreement. On four synthetic calibration worlds, it wins outright when the target depends on disagreement, beats consensus CCA on brain-unique signal (while trailing fMRI alone and concatenation), and loses when consensus or a second vision model is enough. On `THINGS-fMRI`, it scores `0.2808` AUCC against `0.3146`–`0.3287` for consensus methods and `0.4595` for two vision models with no brain data. The auditing routines and dataset-agnostic `audit-pair` CLI are open and self-contained so anyone can inspect the controls, swap in stronger joint constructors, or run the same tests on new paired representations.

---

## 1. Introduction

Human neural datasets are expensive, slow, and often impractical to collect at the scale of modern vision benchmarks. The starting question for this work was how much more signal can be squeezed out of an existing neural dataset by pairing it with frozen vision models (`DINOv2`, `OpenCLIP`, `SigLIP`; Oquab et al., 2024; Cherti et al., 2023; Zhai et al., 2023). Because brain-derived features and vision models already share partial similarity, the bet was that their structural differences — the places where the two disagree — might make a scarce neural dataset more useful for downstream prediction than keeping only what they agree on.

Working with small neural datasets immediately brings in a second issue: at finite sample sizes, mismatched coordinate geometries can hide recoverable signal while sampling noise introduces spurious correlations and distorts dimensionality estimates. Meanwhile, standard alignment metrics (linear CKA, CCA, RDM Spearman) summarize how strongly two sources agree, and variance partitioning or partial regression measure unique variance separately, leaving open whether retaining explicit cross-source disagreement inside a shared representation actually helps downstream prediction.

No neural networks are trained anywhere here. Every biological and vision encoder acts as a frozen feature extractor, and every representation constructor and downstream readout is closed-form linear algebra (regularized CCA, ridge regression, and PCA/SVD). The investigation proceeds in three parts:

1. Check three prerequisites on individual sources (`genesis_core`): linear stimulus recovery across mismatched geometries, confound removal without covariance distortion, and exact rational lower bounds on effective rank.
2. Calibrate a bounded-capacity joint probe (`genesis_core.joint_probe`) on four known-truth synthetic worlds to see when an unsupervised consensus-plus-disagreement representation helps and when it pays a cost.
3. Test the same probe on recorded human `THINGS-fMRI` (Hebart et al., 2023) against single-source, consensus, null, and dual-vision controls.

---

## 2. Results

### 2.1 Cross-backbone retrieval, debiasing, and effective-rank bounds

Before combining two sources, `genesis_core` checks whether paired features from `TRIBE` v2 model-predicted cortical responses (d'Ascoli et al., 2026) and frozen `DINOv2` embeddings (Oquab et al., 2024) carry recoverable shared identity, tolerate confound removal without losing covariance structure, and avoid dimensionality collapse (derivations in Section 4.1):

- **Cross-backbone stimulus retrieval (`95.57%` Top-1):** Because cortical feature dimension greatly exceeds sample size, predicted cortical responses are mapped to `DINOv2` embeddings using dual (sample-space) ridge regression with training-only standardization and inner penalty selection. Because `TRIBE` v2's visual encoder is `V-JEPA-2-Giant` (Assran et al., 2025) rather than `DINOv2`, this retrieval crosses distinct frozen visual backbones through a predicted cortical bottleneck. Across `768` held-out queries ranked against `16` candidates from the same dataset-origin group (COCO, ImageNet, or Scene; distractors may include training images), Top-1 accuracy reaches **95.57%**. A separate matched-64-image protocol reproduces all `330` saved fold-level summary comparisons across `88` folds (`python -m genesis_core records`).
- **Confound removal without covariance distortion (`-37.4%` / `-42.9%` variance):** Even variables that are uncorrelated in the population show accidental linear coupling in finite samples. Projecting out control variables via least squares removes that coupling, and a right-side whitening-and-recoloring transform restores a chosen target covariance $D$ to machine precision while keeping exact orthogonality to the controls. Across `16` regenerated cohorts ($n \in \{512, 768\}$), this reduces full-source agreement standard deviation by **37.4% / 42.9%** while tracking the mean-agreement trade-off (`python -m genesis_core construction`).
- **Exact rational effective-rank bounds ($\ge 5.23$ brain, $\ge 24.1$ vision):** Sample centering, random trace normalization, and small-weight cutoffs can distort singular-value spectra at finite sample sizes. Computed in exact rational arithmetic with no floating-point slack, strict lower bounds on expected effective rank at $n = 4,096$ reach **$\ge 5.23$** for brain-derived features and **$\ge 24.1$** for vision-model features (`python -m genesis_core qualification`). Saved SVD center executions independently check all `768` singular values against supplied interval enclosures, with a tightest relative error of $\approx 2.34 \times 10^{-9}$ against a $6.10 \times 10^{-5}$ tolerance.

With recoverability, debiasing, and non-collapsed rank established, the next step is testing whether keeping cross-source disagreement inside a shared representation helps downstream prediction, or whether consensus alone is enough.

### 2.2 Calibrating the joint representation on synthetic data

Comparing a combined representation against a single source is easy to confound with degrees of freedom: concatenating thousands of brain voxels with `768` vision features simply gives a downstream linear regression more columns to fit. To keep every comparison matched, each constructor in `genesis_core.joint_probe` is unsupervised (zero access to downstream targets $Y$) and must output an exact `(n, c)` matrix at each dimension budget $c$. Every constructor is scored by the same held-out linear ridge readout with inner leave-one-out cross-validation, summarized across budgets by the normalized area under the $\log_2(c)$ curve ($\mathrm{AUCC}$; Section 4.2).

The candidate constructor `Z_Tension` splits the dimension budget $c$ evenly (`50/50`) between a regularized-CCA consensus block ($G$) and a PCA-compressed disagreement block ($T$) built from four singular-value-normalized divergence signals (Section 4.2). The full control suite was first run across four synthetic worlds (`5` seeds, $c \in \{2, 4, 8, 16, 32, 64\}$; Section 4.3) where the true link between sources and targets is known by construction:

| Synthetic calibration world | `N_only` | `M1_only` | `Consensus_CCA` | `Concat_NM1` | `SecondMachine` | `Z_Shuffled` | `Z_LocalGate` | **`Z_Tension`** | Paired $\Delta\mathrm{AUCC}$ (`Z_Tension` vs key control) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Consensus-only null** | `0.3303` | `0.3171` | **`0.7445`** | `0.2726` | `0.2679` | `0.5899` | `0.7443` | `0.6111` | `-0.1334` vs `Consensus_CCA` ($p=1.00$) |
| **Brain-unique signal** | **`0.7428`** | `0.1625` | `0.6148` | `0.7190` | `0.2546` | `0.4600` | `0.6174` | `0.7167` | `+0.1019` vs `CCA`, `+0.4621` vs `2ndMach` ($p=0.00$) |
| **Disagreement interaction** | `0.4137` | `0.4283` | `0.3871` | `0.5599` | `0.4329` | `0.2709` | `0.3886` | **`0.6777`** | `+0.1178` vs `Concat`, `+0.2906` vs `CCA` ($p=0.00$) |
| **Second-vision confound** | `0.0910` | `0.2891` | `0.2847` | `0.2856` | **`0.7516`** | `0.2322` | `0.2847` | `0.2447` | `-0.5069` vs `SecondMachine_M1M2` ($p=1.00$) |

The synthetic runs separate all four settings: `Z_Tension` pays a dimension-budget penalty when consensus alone suffices (`-0.1334` vs. CCA) or when a second vision source drives the target (`-0.5069` vs. the two-vision-model control). On brain-unique targets, brain-only PCA (`0.7428`) and concatenation (`0.7190`) edge out `Z_Tension` (`0.7167`), though `Z_Tension` still beats consensus CCA (`+0.1019`) and the two-vision-model control (`+0.4621`, best $R^2 = 0.9786$). When the target depends on cross-source disagreement interaction, `Z_Tension` (`0.6777`) wins outright against every baseline and null control (best $R^2 = 0.9875$, all one-sided paired bootstrap $p = 0.0000$).

Next, the same probe was run on recorded human brain activity.

### 2.3 Testing on recorded human `THINGS-fMRI`

Section 2.1 used model-predicted cortical responses (`TRIBE` v2), which are convenient for controlled correspondence and rank checks but are not direct biological measurements. For real brain recordings, the probe uses `THINGS-data` (Hebart et al., 2023): `8,740` natural object images across `720` everyday concepts (`8,640` training images plus `100` repeated out-of-distribution test images) viewed by `3` human participants during fMRI scanning.

Each participant's ventral visual cortex voxels (`6,874 / 6,012 / 5,065` voxels) are paired with frozen `DINOv2` embeddings, and the same pipeline is repeated on early visual cortex (`2,585 / 2,922 / 2,162` voxels) as an anatomical control focused on low-level visual edges rather than object semantics. Downstream targets $Y$ are the `66`-dimensional `SPoSE` human object-similarity dimensions (Hebart et al., 2020; Hebart et al., 2023) scored under 5-fold concept-disjoint cross-validation, out-of-distribution generalization on the `100` held-out images, and `272,581` human behavioral odd-one-out triplets (`31,394` val/test). Alongside single-source baselines, CCA, concatenation, and null controls, the benchmark includes averaged cosine kernel PCA (`Consensus_Barycenter`) and a zero-brain control combining `DINOv2` with language-aligned `OpenCLIP` + `SigLIP` embeddings (`SecondMachine_M1M2`; full control list in Section 4.3):

| Model | Ventral 5-fold `AUCC` | Ventral `R²@128` | Ventral `RDM@128` | Triplet acc.`@128` | OOD `R²@128` | Early cortex `AUCC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `N_only` (fMRI alone) | `0.2399` | `0.2461` | `0.6518` | `0.5561` | `0.2158` | `0.0718` |
| `M1_only` (`DINOv2` alone) | `0.2581` | `0.4177` | `0.6048` | `0.5958` | `0.5052` | `0.2581` |
| `Consensus_CCA` | `0.3146` | `0.4181` | `0.7530` | `0.6110` | `0.4806` | `0.2385` |
| `Consensus_Barycenter` | `0.3287` | `0.4900` | `0.7613` | `0.6033` | `0.4287` | `0.2694` |
| `Concat_NM1` | `0.2939` | `0.4353` | `0.7186` | `0.6124` | `0.5365` | `0.2590` |
| `Z_LocalGate_Null` | `0.3152` | `0.4186` | `0.7520` | `0.6089` | `0.4858` | `0.2382` |
| `Z_Tension_Shuffled` | `0.2537` | `0.3568` | `0.7123` | `0.5993` | `0.4312` | `0.1846` |
| **`Z_Tension`** | `0.2808` | `0.4046` | `0.7167` | `0.5977` | `0.4716` | `0.2197` |
| **`SecondMachine_M1M2`** | **`0.4595`** | **`0.6390`** | **`0.8381`** | **`0.6415`** | **`0.6781`** | **`0.4595`** |

On 5-fold cross-validation AUCC in ventral visual cortex, `Z_Tension` (`0.2808`) beats fMRI alone (`+0.0408`), `DINOv2` alone (`+0.0227`), and its row-shuffled disagreement null (`+0.0270`, all $p = 0.0000$). Moving to early visual cortex drops fMRI alone from `0.2399` to `0.0718` and pulls `Z_Tension` (`0.2197`) below `DINOv2` alone (`0.2581`), consistent with ventral object structure rather than low-level edges. At $c = 128$, however, `DINOv2` alone still edges out `Z_Tension` on both 5-fold $R^2$ (`0.4177` vs. `0.4046`) and out-of-distribution $R^2$ (`0.5052` vs. `0.4716`).

Still, `Z_Tension` loses to simpler consensus methods — trailing averaged cosine kernel PCA (`-0.0479`), local gating (`-0.0345`), regularized CCA (`-0.0339`), and Frobenius-balanced concatenation (`-0.0131`) — and loses by a wide margin to combining two vision models with zero brain data (`0.4595` AUCC; `0.6781` OOD $R^2$ at $c=128$; `-0.1787`, $p = 1.00$). What this rules out is specific: a 50/50 unsupervised PCA disagreement split with linear ridge readouts does not help on static 720-concept `THINGS` object-similarity targets. It does not affect the correspondence, debiasing, or effective-rank results in Section 2.1, and it leaves open whether disagreement features help on non-static tasks, distribution shifts, or cleaner neural recordings where language-aligned vision models do not already cover the target.

---

## 3. Discussion & Next Steps

I suggest two likely reasons static `THINGS` object-similarity targets fall into this pattern, though neither was isolated with a separate ablation here. First, the `66`-d `SPoSE` dimensions already sit close to language-aligned vision models (`OpenCLIP`/`SigLIP`), giving a second vision source a much cleaner signal than noisy single-trial fMRI — a confound that single-source baselines hide. Second, if these static targets do not depend on cross-source disagreement, giving half of a tight dimension budget $c$ to leading PCA components of raw fMRI residuals likely packs that half with high-variance physiological noise instead of shared signal.

Three practical steps follow from this:

1. **Build on the harness or audit arbitrary paired sources:** The codebase is open and self-contained so anyone can plug in their own paired feature matrices, replace the 50/50 linear PCA constructor with a stronger joint method, or reuse the same matched-capacity controls and leakage checks directly via the dataset-agnostic CLI (`audit-pair`) on any `(A, B, Y)` files (`.npy`/`.csv`/`.tsv`) without requiring neuroimaging data:
   ```bash
   python -m genesis_core audit-pair --a family_a.npy --b family_b.npy --y targets.npy --out receipt.json
   ```
2. **Formalize finite-sample rank-correlation inference:** A companion preprint on finite-sample bias and Efron–Stein concentration bounds for pairwise rank correlation (RSA) is in preparation to separate genuine structural similarity from finite-sample noise.
3. **Move beyond passive static object-similarity targets:** Recent multimodal cortical encoding results (`TRIBE` v2; d'Ascoli et al., 2026) show that cross-modal interaction gains peak in association cortex (temporo-parietal-occipital junction and prefrontal cortex) under dynamic audiovisual and language streams rather than in visual cortex on static images, while passive viewing still omits active behavior. Testing beyond static `THINGS` targets on dynamic multimodal streams, distribution shifts, or larger open-weight model sweeps targets the setting where cross-source disagreement might actually carry predictive load.

---

## 4. Methods

### 4.1 Source-auditing derivations (`genesis_core`)

**Dual ridge retrieval.** Given `TRIBE` v2 predicted cortical features $N \in \mathbb{R}^{n \times d_N}$ and frozen `DINOv2` embeddings $M \in \mathbb{R}^{n \times d_M}$ with $d_N \gg n$, primal ridge regression requires inverting the $d_N \times d_N$ feature covariance $N^\top N$. Written in dual (sample-space) form, the same regression inverts the $n \times n$ sample similarity matrix $K$ instead: each held-out query $N_q$ is compared against training cortical responses $N$ to form similarity weights, which combine the training vision features $M$ into a predicted embedding $\widehat{M}_q$. Dividing by $d_N$ normalizes the scale of $K$ so the ridge penalty $\alpha$ does not drift with feature dimension:

$$K = \frac{N N^\top}{d_N}, \qquad \widehat{M}_q = \frac{N_q N^\top}{d_N}(K + \alpha I)^{-1} M.$$

Standardization and inner penalty selection are fit on training data only.

**Simultaneous debiasing and covariance restoration.** Projecting centered control variables $Q$ out of a feature matrix $S$ via least squares produces residuals $R$ with $Q^\top R = 0$, but projecting out directions deforms the sample covariance from the target $D$ into $C$. Right-multiplying $R$ by $C^{-1/2}$ whitens $C$ back to the identity matrix $I$, and right-multiplying by $D^{1/2}$ recolors $I$ to exact covariance $D$:

$$R = S - Q\arg\min_B \|S - QB\|_F^2, \qquad C = \frac{R^\top R}{n-1}, \qquad \widetilde{S} = R C^{-1/2} D^{1/2}.$$

Because whitening and recoloring act on the right, orthogonality to $Q$ is preserved: $Q^\top \widetilde{S} = (Q^\top R) C^{-1/2} D^{1/2} = 0$, while $\frac{1}{n-1}\widetilde{S}^\top \widetilde{S} = D$ holds to machine precision. To avoid numerical blow-up when inverting eigenvalues in $C^{-1/2}$, inputs with relative eigenvalue ratio $\le 10^{-12}$ are rejected.

**Exact rational dimensionality bounds.** Lower bounds on expected effective rank across the certified perturbation grid ($n = 4,096$) are computed in exact rational arithmetic (`fractions.Fraction`), accounting for sample centering, random trace normalization, and small-weight cutoffs without floating-point slack, alongside interval-enclosure checks on all `768` saved SVD singular values.

### 4.2 Bounded-capacity contract and `Z_Tension` construction (`genesis_core.joint_probe`)

Every constructor implements an unsupervised `fit(N_tr, M1_tr, M2_tr?)` / `transform(...)` contract with zero access to downstream targets $Y$ and exact output shape `(n, c)` at each dimension budget $c$. Downstream evaluation fits a closed-form linear ridge readout from the `(n, c)` representation to $Y$, selecting the regularization penalty via inner leave-one-out cross-validation (LOOCV) on training folds only. Held-out $R^2$ across budgets is summarized by the normalized area under the $\log_2(c)$ curve ($\mathrm{AUCC}$).

For any paired sources $(A, B)$, `Z_Tension` splits the dimension budget $c$ evenly (`50/50`) into a shared consensus block $G$ and a cross-source disagreement block $T$, outputting $Z = [G, T] \in \mathbb{R}^{n \times c}$:

- **Consensus half ($G$, $c/2$ dims):** Regularized CCA aligns $A$ and $B$ into matched canonical coordinates $U_A, U_B$ and averages them: $G = \tfrac{1}{2}(U_A + U_B)$.
- **Disagreement half ($T$, $c/2$ dims):** Four divergence blocks are formed:
  1. $U_A - U_B$, capturing aligned global directions where $A$ and $B$ disagree on specific stimuli;
  2. $R_A = A - \mathrm{ridge}(B \to A)$, capturing linear structure unique to $A$ that $B$ cannot predict;
  3. $R_B = B - \mathrm{ridge}(A \to B)$, capturing linear structure unique to $B$ that $A$ cannot predict;
  4. $d_A(x, \text{anchors}) - d_B(x, \text{anchors})$, comparing each sample's distances to a fixed training anchor set in $A$ versus $B$ to capture local neighborhood disagreement missed by global linear residuals.

Each block is divided by its leading singular value to equalize numerical scales before horizontal stacking and PCA compression to $c/2$ dimensions.

### 4.3 Control suite and synthetic worlds

Every control outputs the same `(n, c)` shape at every budget $c$:

- **Single-source baselines:** `N_only` and `M1_only` take plain PCA of one source alone.
- **Consensus and naive fusion:** `Consensus_CCA` uses regularized CCA consensus alone; `Consensus_Barycenter` runs kernel PCA on the averaged cosine similarity matrix $\tfrac{1}{2}(K_A + K_B)$; `Z_G_only` ablates $T$ from `Z_Tension`; `Concat_NM1` applies Frobenius-balanced concatenation followed by PCA.
- **Mechanism nulls:** `Z_Tension_Shuffled` randomly permutes rows of $T$ to check whether $T$ carries stimulus-aligned signal beyond extra dimensions. `Z_LocalGate_Null` computes a soft per-sample switch $w(x)\cdot U_A(x) + (1 - w(x))\cdot U_B(x)$ weighted by each source's local $k$-NN cosine density, testing whether local source selection suffices without disagreement features.
- **Dual-vision controls:** `SecondMachine_M1M2` and `Z_Tension_M1M2` replace brain-derived features entirely with a second language-aligned vision source (`OpenCLIP` + `SigLIP`).

The four synthetic calibration worlds (`5` seeds, $c \in \{2, 4, 8, 16, 32, 64\}$) vary how $Y$ is generated from latent factors: (1) **consensus-only null**, where $Y$ depends only on the shared factor; (2) **brain-unique signal**, where $Y$ depends on structure in $N$ absent from $M_1$; (3) **disagreement interaction**, where $Y$ depends on divergence between $N$ and $M_1$ that averaging cancels; and (4) **second-vision confound**, where $Y$ is driven by a second vision source $M_2$ absent from noisy $N$.

### 4.4 Leakage checks and receipts

To guard against target leakage and silent budget violations, automated checks verify that permuting the rows of $Y$ drops held-out $R^2$ below `0.05` across every constructor, while a deliberately target-peeking baseline triggers a failure above `0.90`. Any constructor returning the wrong column count ($c + 1$) or non-finite values raises `ValueError`. Each run writes a JSON receipt with its random seed and git commit hash alongside package-level SHA-256 verification (`verify.py`).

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

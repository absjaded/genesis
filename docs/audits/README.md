# Empirical Case Studies (`docs/audits/`)

Genesis separates its **Core Engine** from the **Empirical Case Studies** run on top of it:

- **Core Engine (`src/genesis_core/`):** Dataset-agnostic representation auditing (`audit_pair`, `audit_triad`), matched-capacity constructors (`Z_Tension`, `Z_Tension_Gated`), anti-leakage canary verification, exact finite-sample diagnostics, and rational effective-rank bounds.
- **Empirical Case Studies (this directory + `TECHNICAL_NOTE.md`):** Concrete tests evaluating how those Core Engine primitives behave on real biological datasets, reporting both positive findings and honest negatives/nulls.

| Case Study | Dataset & Setting | Key Result |
| :--- | :--- | :--- |
| [Case Study 1 — `THINGS-fMRI`](../../TECHNICAL_NOTE.md) | Static human ventral/early visual cortex paired with frozen vision backbones (`DINOv2`, `OpenCLIP`, `SigLIP`) | Clean negative: on passive object viewing, 50/50 disagreement trails consensus and dual-vision controls. |
| [Case Study 2 — `NLB'21 Area2_Bump` (3-Way Triad)](area2_bump_triad.md) | Closed-loop macaque somatosensory cortex (`Area 2`), biomechanical 2-link arm (`Body`), and self-supervised `SensorimotorForwardRNN` (`Model`) | **92.4%** of raw `Brain–RNN` CKA is body-mediated (`0.266 → 0.020`); `OOD` kinematics collapse while `Area 2` holds; `T3-A` flags `82.5×` hubness leak on `Brain ↔ RNN`. |

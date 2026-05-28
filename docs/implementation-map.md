# Implementation Map

Source files in this repository carry no inline comments or docstrings. This document is the
authoritative record of where each manuscript element is implemented and which equation, table, or
figure it corresponds to. Section, equation, and table numbers refer to the PhysMel manuscript.

## Model and method

| Manuscript element | Eq / Tab / Fig | Module | Notes |
|---|---|---|---|
| Hazard model, static reduction | Eq. 1 | `dynamics/hazard.py` | `cox_partial_hazard`; reduces to static when f_traj = 0 |
| MIL attention pooling over patch embeddings | Eq. 2 | `dynamics/blend.py` | `AttentionPool`; a_i = softmax(w·tanh(V h_i)), V in R^{128x768}; 768-d context then linear 768→256 = z_path |
| Gated multimodal fusion | Eq. 3 | `dynamics/blend.py` | `GatedFusion`; z_0 = g⊙W_p z_path + (1-g)⊙W_g z_gen, g = sigmoid(W_f[z_path;z_gen]); missing modality replaced by zeros |
| TME anchoring of (T_0, I_0) | §4.3 | `dynamics/blend.py` | `TmeAnchor`; learned affine of aggregated tumor-promoting vs tumor-opposing LM22 fractions writes the first two latent coordinates |
| ODE parameter head | Eq. 6 | `dynamics/rates.py` | `OdeParameterHead`; theta = softplus(W_ode z_0 + b), theta = {r,K,k,alpha,beta,delta,gamma} |
| Lotka-Volterra tumor-immune RHS | Eq. 4-5 | `dynamics/flux.py` | `LotkaVolterraField`; logistic growth, immune killing, basal influx, recruitment, turnover, exhaustion |
| Neural residual terms f^T, f^I | Eq. 4-5 | `dynamics/flux.py` | `NeuralResidual`; two-layer MLP, 64 hidden, GELU, L2-regularized |
| Latent state-space world model | Eq. 7 | `dynamics/model.py` | `WorldModel`; dz/dt = [Tdot, Idot] (physics dims) concatenated with GRU-cell latent dynamics g_phi(z), projected back to R^d |
| ODE integration, dopri5, 0→365 d, 100 points | §4.3, §4.7 | `dynamics/integrator.py`, `forecast/assemble.py` | `DopriSolver` (torchdiffeq) default; `FixedStepSolver` (RK4) fallback for CPU/tests |
| Physics constraint: positivity | §4.3 (1) | `dynamics/penalties.py` | `positivity_penalty`; sum_t [max(0,-T)^2 + max(0,-I)^2] |
| Physics constraint: bounded growth (T ≤ K) | §4.3 (2) | `dynamics/penalties.py` | `bounded_growth_penalty`; sum_t max(0, T-K)^2 |
| Physics constraint: bounded total activity | §4.3 (3) | `dynamics/penalties.py` | `bounded_activity_penalty`; S = T+I within [c_min, c_max] from CIBERSORTx range |
| Aggregate physics loss | §4.5 | `dynamics/penalties.py` | `physics_penalty` = positivity + bounded growth + bounded activity |
| Trajectory feature: cumulative tumor burden AUC_T | §4.4 | `dynamics/path.py` | trapezoidal integral of T(t) |
| Trajectory feature: immune engagement AUC_I | §4.4 | `dynamics/path.py` | trapezoidal integral of I(t) |
| Trajectory feature: equilibrium classification | §4.4 | `dynamics/path.py` | one-hot {immune control T(T_max)<T_thresh, immune escape T(T_max)>K/2, oscillatory CV(T_final_quarter)>0.2} |
| Trajectory feature: time-to-critical-threshold tau_crit | §4.4 | `dynamics/path.py` | first t with T(t) > T_thresh (75th pct of baseline tumor fractions); else T_max |
| Trajectory feature vector assembly | §4.4 | `dynamics/path.py` | `trajectory_features` returns 7-d [AUC_T, AUC_I, onehot(3), tau_crit, cv_final_quarter] so [z_0;f_traj] in R^{d+7} |
| Cox negative partial log-likelihood (Breslow) | Eq. 9 | `dynamics/hazard.py` | `cox_partial_likelihood`; risk set R(t_i) = {j : t_j >= t_i} |
| Composite training objective | Eq. 8 | `forecast/train.py` | L = L_cox + lambda_p L_phys + lambda_r L_reg, L_reg = squared L2 norm of residual-MLP weights |

## Datasets and preprocessing

| Manuscript element | Section | Module | Notes |
|---|---|---|---|
| TCGA-SKCM cohort assembly (N=470) | §4.6 | `feeds/intake.py` | `SyntheticCohort` shapes match; manifest loader reads precomputed embeddings when present |
| WSI tessellation 256x256 @ 20x, Otsu tissue filter | §4.2 | docs only | tessellation is an offline preprocessing step; embeddings are consumed precomputed |
| scGPT top-2000 variable genes, CLS embedding | §4.2 | `feeds/encoding.py` | `ScgptEncoder` produces 512-d genomics embedding |
| Cross-platform quantile normalization (GSE cohorts) | §4.2 | `feeds/intake.py` | genomics-only cohorts route through the gating mechanism |
| CIBERSORTx LM22 deconvolution, compartment aggregation | §4.3 | `feeds/intake.py`, `dynamics/blend.py` | tumor-promoting {M2 macro, Treg, mast}, tumor-opposing {CD8+ T, NK, M1 macro, gamma-delta T} |

## Metrics, statistics, and reported results

| Manuscript element | Eq / Tab / Fig | Module | Notes |
|---|---|---|---|
| Harrell concordance index | §4.8 | `verification/skill.py` | `concordance_index` |
| Time-dependent AUC at 1/3/5 years | §4.8 | `verification/skill.py` | `time_dependent_auc` |
| Integrated Brier score | §4.8 | `verification/skill.py` | `integrated_brier_score` |
| Bootstrap confidence intervals (1000 resamples) | §4.8 | `verification/significance.py` | `bootstrap_ci` |
| Paired permutation test (10000 draws) + Holm-Bonferroni | §4.8, Tab. S8 | `verification/significance.py` | `paired_permutation_test`, `holm_bonferroni` |
| Log-rank test for regime stratification | §2.5, §4.8 | `verification/significance.py` | `logrank_test` |
| Spearman correlation (ODE params vs markers) | §2.5, §4.8 | `verification/significance.py` | `spearman_correlation` |
| Main survival comparison | Tab. 1 | `configs/experiment/main.json` | OS C-index 0.743±0.024, MFS 0.721±0.028, GSE65904 0.665±0.034 |
| Ablation study (remove-and-measure) | Tab. 2 | `configs/experiment/ablation_*.json` | one config per row |
| Cross-modal subtype analysis | Tab. 3 | `configs/experiment/ablation_{pathology,genomics}_only.json` | genomics-only / pathology-only initialization |
| Retrospective concordance with prognostic factors | Tab. 4 | `forecast/score.py` | Cohen kappa via `verification/significance.py` |
| Three dynamical regimes (control/escape/oscillatory) | §2.5, Fig. 2 | `dynamics/path.py`, `forecast/score.py` | regime assignment from trajectory endpoint and CV |
| Mechanistic dominance ratio MDR | §2.5 | `forecast/score.py` | ratio of LV gradient norm to total dynamics gradient norm |
| Interaction ratio (synergy) | §2.3, Tab. 2 | `forecast/score.py` | joint improvement / sum of individual contributions |

## Configuration, runtime, and interface

| Concern | Module | Notes |
|---|---|---|
| Frozen typed configuration schema | `namelist/spec.py` | dataclasses ModelCfg, DataCfg, TrainCfg, EvalCfg, ExperimentCfg |
| Layered config resolution | `namelist/reader.py` | code defaults → JSON file (`extends` chain) → PHYSMEL_* env → CLI key=value |
| Component interfaces | `feeds/intake.py`, `feeds/encoding.py`, `dynamics/integrator.py`, `archive/sink.py` | typing.Protocol for cohort, encoder, solver, sink — each beside its implementation |
| Deterministic seeding | `archive/entropy.py` | `set_seed` seeds python/numpy/torch and returns the value stored in checkpoints |
| Device selection | `archive/hardware.py` | `resolve_device` |
| Logging setup | `archive/journal.py` | module-level logging, no bare print in library code |
| Atomic checkpoint writes | `archive/store.py` | tmp file + os.replace |
| Composition root | `forecast/assemble.py` | builds the world model and wires the feeds to the dynamics from a resolved config |
| Command dispatch | `operations/commands.py`, `operations/__main__.py` | subcommands fit / evaluate / infer / export-trace |

# Deviations

Each entry records an intentional departure from a literal reading of the manuscript, with the
section it relates to and the reasoning. Numerical results reported in the paper derive from the
real cohorts, which are not redistributed here; none of the items below alter the scientific
content of the method.

1. Trajectory-feature dimension. The framework figure labels the trajectory feature vector as
   four named features while §4.4 states the concatenated vector [z_0; f_traj] lies in R^{d+7}.
   We emit a seven-dimensional f_traj = [AUC_T, AUC_I, equilibrium one-hot (3), tau_crit,
   final-quarter coefficient of variation], which makes [z_0; f_traj] in R^{d+7} with d = 128. The
   coefficient of variation is already computed for the oscillatory-regime decision in §4.4, so it
   is reused rather than introduced. See `dynamics/path.py`.

2. Slide-level embedding dimension. Eq. 2 writes z_path as the attention-weighted sum of the
   768-dimensional patch embeddings, while Eq. 3 requires z_path in R^256 (W_p in R^{d x 256}). We
   pool to a 768-dimensional context and apply a learned linear map 768 → 256 to obtain z_path in
   R^256. See `dynamics/blend.py`.

3. Configuration format. The repository uses composable JSON configuration files with an `extends`
   chain rather than YAML; the smoke configuration is `configs/experiment/_smoke.json`. This is a
   project-stack choice and does not affect any default value, all of which match §4.4/§4.5/§4.7.

4. Data availability. The TCGA-SKCM, GSE65904, GSE19234, and GSE72056 cohorts are not redistributed.
   The cohort adapter produces deterministic structured-synthetic samples with matching shapes and
   recoverable survival signal so the pipeline and tests run end to end; precomputed real embeddings
   are consumed through a manifest adapter when provided. Real-data access URLs are documented in
   `docs/project-context.md` and the README.

5. Mixed precision. The manuscript reports training on a single A100 but does not state a mixed-
   precision mode. The default precision is fp32 with AMP available as an optional configuration
   flag, off by default.

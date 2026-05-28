# Repository Plan

## Architecture

The package is organized as a numerical forecasting system, one subpackage per role in the
forecast pipeline. Run configuration is assembled in `namelist`; data assimilation (the shared
record types, the cohort intake, and the feature encoders) lives in `feeds`; the dynamical core
(the world model, its ODE field, parameter and fusion heads, survival head, trajectory features,
physics penalties, and the trajectory integrator) lives in `dynamics`; the run workflows live in
`forecast`; forecast verification (skill scores and significance tests) lives in `verification`;
output handling and ground-support utilities live in `archive`; the command surface (the cockpit)
lives in `operations`. The ports-and-adapters split is dissolved: each interface lives beside its
implementation.

    src/physmel/
      namelist/      spec, reader
      feeds/         records, intake, encoding
      dynamics/      model, flux, rates, blend, hazard, path, penalties, integrator
      forecast/      assemble, train, score, predict
      verification/  skill, significance
      archive/       sink, store, hardware, journal, entropy
      operations/    __main__, commands

## Module responsibilities

- `namelist` — frozen dataclass schema (`spec`) and a layered loader (`reader`): code defaults →
  JSON with `extends` → `PHYSMEL_*` env → CLI key=value.
- `feeds` — `records` holds the shared dataclasses (`BiologicalSample`, `EncodedCohort`, `Batch`,
  `WorldOutput`) and the array aliases; `intake` defines the `CohortSource` interface together with
  the structured-synthetic / manifest-backed cohort generators for TCGA-SKCM / GSE65904 / GSE19234
  and batch assembly; `encoding` defines the `FeatureEncoder` interface together with the structured
  and manifest encoders.
- `dynamics` — the world model and its losses as pure `torch.nn.Module`s and functions: MIL
  attention, gated fusion, TME anchor (`blend`), the ODE parameter head (`rates`), the
  Lotka-Volterra field with neural residuals (`flux`), the latent state-space world model (`model`),
  physics penalties (`penalties`), trajectory feature extraction (`path`), the Cox partial-likelihood
  objective (`hazard`), and the `OdeField` / `TrajectorySolver` interfaces with the torchdiffeq
  dopri5 solver and an RK4 fixed-step fallback (`integrator`). No file system, no config objects in
  the science modules.
- `forecast` — `assemble` is the composition root building a configured world model and wiring the
  feeds into the dynamics; `train` runs the AdamW + cosine-with-warmup loop with the composite loss;
  `score` runs the metric and statistics battery; `predict` produces a single-patient trajectory and
  risk.
- `verification` — concordance index, time-dependent AUC, Brier score (`skill`); bootstrap CI,
  paired permutation test, Holm-Bonferroni, log-rank, Spearman, Cohen kappa (`significance`). NumPy
  only.
- `archive` — the `ArtifactSink` interface with the atomic checkpoint / JSON-lines file sink
  (`sink`), atomic writes (`store`), device resolution (`hardware`), logging (`journal`), and
  deterministic seeding (`entropy`).
- `operations` — a hand-rolled subcommand dispatcher exposing `fit`, `evaluate`, `infer`,
  `export-trace`.

## Dependencies (pinned)

- python 3.10+ (developed and gated on 3.13)
- torch == 2.1.* with torchdiffeq for differentiable integration
- numpy for arrays and all statistics
- dev: ruff, black, isort, mypy, pytest, pre-commit

No YAML, TOML, scikit-learn, scipy, or Hydra dependency: configuration is JSON, statistics are
NumPy.

## Test coverage

`tests/` spans shape, physics-invariant, single-batch overfit, metric correctness, gradient flow,
statistics, determinism, configuration loading, numerical regression, and one end-to-end training
smoke that runs two optimizer steps on `configs/experiment/_smoke.json`.

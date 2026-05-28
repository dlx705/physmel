# PILOT'S OPERATING HANDBOOK — physmel

**Aircraft:** PhysMel · physics-constrained tumor-immune world model for personalized melanoma
metastasis risk · *npj Digital Medicine* (2026)

This handbook is the authoritative operating document for the `physmel` forecasting system. It
turns single-timepoint histopathology and bulk transcriptomics into personalized tumor-immune risk
*trajectories*: frozen foundation-model embeddings (UNI or CONCH for pathology, scGPT for genomics)
initialize a latent state that is propagated through a Lotka-Volterra tumor-immune ODE inside a
latent state-space world model, after which trajectory-level features drive a Cox proportional
hazards layer for overall and metastasis-free survival. Operate the system only as described herein.

Read SECTION 1 before first flight. SECTION 2 is the normal checklist flow from cold-and-dark to a
completed run. SECTION 3 and 4 are reference. SECTION 5 holds the data, ethics, and citation records.

---

## SECTION 1 — LIMITATIONS

These are operating limits and must not be exceeded without revalidation.

**1.1 Powerplant / required equipment.**

| Item | Limit |
|---|---|
| Python | >= 3.10 |
| PyTorch | 2.1.x |
| ODE integration | `torchdiffeq` >= 0.2.3 (Dormand-Prince `dopri5`) |
| Numerics | `numpy` >= 1.24 |
| Devices | single CPU or single CUDA device (no multi-GPU schedule) |

**1.2 System description (forecasting-system organization).** The airframe is organized as a
numerical forecasting stack, one subpackage per role:

| Subpackage | Role on board |
|---|---|
| `physmel.namelist` | run configuration — frozen-dataclass `spec` + JSON/env `reader` |
| `physmel.feeds` | data assimilation — shared `records`, cohort `intake`, feature `encoding` |
| `physmel.dynamics` | dynamical core — world `model`, ODE `flux`, `rates`, `blend`, `hazard`, `path`, `penalties`, `integrator` |
| `physmel.forecast` | run workflows — `assemble`, `train`, `score`, `predict` |
| `physmel.verification` | forecast verification — `skill` scores, `significance` tests |
| `physmel.archive` | outputs & ground support — `sink`, `store`, `hardware`, `journal`, `entropy` |
| `physmel.operations` | cockpit — command dispatcher (`fit` / `evaluate` / `infer` / `export-trace`) |

**1.3 Operating envelope.**

- **WARNING — Reported magnitudes require the real cohorts.** Absent a real `.npz` manifest, the
  assimilation feed draws a deterministic structured-synthetic cohort with matching shapes and
  recoverable survival signal. That configuration exercises the entire pipeline offline but **will
  not** reproduce the published numbers in SECTION 3.
- **CAUTION — No trained weights are distributed.** Checkpoints are produced locally by `fit` and
  store model state, seed, calibrated threshold, resolved configuration, and validation metrics.
  Weights are available upon reasonable request.
- Immune deconvolution is performed externally through the public CIBERSORTx LM22 portal
  (https://cibersortx.stanford.edu/); it is not run inside this airframe.

---

## SECTION 2 — NORMAL PROCEDURES

Complete each checklist item (☐) in order.

**2.1 Pre-flight — installation.** Choose one fuel source.

pip:
```bash
☐  pip install "torch==2.1.*" torchdiffeq numpy
☐  pip install -e . --no-deps
```
conda:
```bash
☐  conda env create -f environment.yml
☐  conda activate physmel
```
Docker:
```bash
☐  docker build -t physmel:latest .
☐  docker run --rm physmel:latest --help
```
Development toolchain (`ruff`, `black`, `isort`, `mypy`, `pytest`, `pre-commit`):
```bash
☐  make dev
```

**2.2 Engine run-up — functional check.** Confirm the full pipeline turns over before a real run
(two-step synthetic training, offline):
```bash
☐  python -m physmel.operations fit --config configs/experiment/_smoke.json --out runs/smoke
```

**2.3 Departure — training.** One command per reported experiment; each writes per-seed checkpoints
under `runs/<name>/`.
```bash
# primary TCGA-SKCM result (five seeds)
☐  python -m physmel.operations fit --config configs/experiment/main.json

# Table 2 ablations, e.g.
☐  python -m physmel.operations fit --config configs/experiment/ablation_lv_to_neuralode.json
☐  python -m physmel.operations fit --config configs/experiment/ablation_static_z0.json
☐  python -m physmel.operations fit --config configs/experiment/ablation_cibersortx_uniform.json

# external validation
☐  python -m physmel.operations fit --config configs/experiment/supplementary_gse65904.json
```
`configs/experiment/main.json` carries the reported profile: AdamW, learning rate 1e-4, weight decay
1e-5, cosine annealing over 200 epochs with a 10-epoch warmup, batch size 32, latent dimension 128,
prediction horizon 365 days integrated at 100 points with the Dormand-Prince solver, physics weight
0.1, residual weight 0.01, and seeds 42/123/456/789/1024.

**NOTE — Trim adjustments.** Any field can be overridden inline as `key=value`:
```bash
☐  python -m physmel.operations fit --config configs/experiment/main.json train.lr=5e-5
```
Environment overrides use the `PHYSMEL_` prefix with `__` for nesting (e.g. `PHYSMEL_TRAIN__LR=5e-5`).

**2.4 Approach — evaluation, inference, trace.**
```bash
# score a checkpoint on the held-out split
☐  python -m physmel.operations evaluate --config configs/experiment/main.json --ckpt runs/main/seed_42.ckpt

# predict risk + dynamical regime for one patient
☐  python -m physmel.operations infer --config configs/experiment/main.json --ckpt runs/main/seed_42.ckpt --patient 0

# write one predicted trajectory to a file
☐  python -m physmel.operations export-trace --config configs/experiment/main.json --ckpt runs/main/seed_42.ckpt --out trace.json
```

---

## SECTION 3 — PERFORMANCE

Reported numbers (mean +/- std across 5 folds x 5 seeds). Each endpoint is reached by training the
listed config, then scoring the resulting checkpoint with `python -m physmel.operations evaluate
--config <config> --ckpt <ckpt>`.

| Endpoint | Config | Reported value |
|---|---|---|
| TCGA-SKCM overall-survival C-index | `main.json` | 0.743 +/- 0.024 |
| TCGA-SKCM metastasis-free-survival C-index | `main.json` | 0.721 +/- 0.028 |
| GSE65904 overall-survival C-index | `supplementary_gse65904.json` | 0.665 +/- 0.034 |
| GSE19234 overall-survival C-index (exploratory) | `supplementary_gse19234.json` | 0.641 +/- 0.048 |
| Hazard ratio, immune escape vs. immune control | `main.json` | 2.84 (95% CI 1.92-4.21) |
| Physics x foundation-model interaction ratio | Table 2 | 1.23 |

**CAUTION.** These targets require the real cohorts and the per-fold protocol; runs on the synthetic
cohort exercise the full pipeline but will not reach the published magnitudes.

---

## SECTION 4 — WEIGHT & POWER (compute budget)

| Stage | Hardware | Cost |
|---|---|---|
| UNI patch embedding (470 slides, ~8,200 patches each) | 1x A100 40GB | ~2.5 GPU-hours |
| scGPT expression encoding | 1x A100 40GB | ~0.3 GPU-hours |
| world-model training, per cross-validation fold | 1x A100 40GB | ~1.5 GPU-hours |
| full pipeline | 1x A100 40GB | ~10 GPU-hours |

Training runs on a single device; embeddings are cached once and reused across folds and seeds.

---

## SECTION 5 — SUPPLEMENTS

**5.1 Datasets.** PhysMel consumes pre-computed embeddings rather than raw slides;
`scripts/prepare_data.sh` documents the per-slide tessellation, foundation-model encoding, and
CIBERSORTx deconvolution steps and the `.npz` manifest format consumed through `data.manifest_path`.
The public cohorts must be downloaded separately under their own licenses.

| Cohort | Role | N | Modalities | Source | Access |
|---|---|---|---|---|---|
| TCGA-SKCM | primary benchmark | 470 | WSI + RNA-seq + clinical + mutations | [GDC](https://portal.gdc.cancer.gov/projects/TCGA-SKCM) (Release 40) | NIH Genomic Data Sharing Policy |
| GSE65904 | external validation | 214 | microarray expression | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65904) | public |
| GSE19234 | exploratory validation | 44 | microarray expression | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19234) | public |
| GSE72056 | TME reference (CIBERSORTx check) | 19 patients / 4,645 cells | scRNA-seq | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72056) | public |

**5.2 Ethics.** The study uses only publicly available, de-identified datasets (TCGA-SKCM, GSE65904,
GSE19234, GSE72056) collected under the institutional review board approvals and informed-consent
procedures of their original publications. No additional ethics approval was required for this
computational analysis, and no private or clinical data were collected.

**5.3 Code availability.** The following statement appears in the manuscript:

> The PhysMel framework is implemented in Python 3.10 using PyTorch 2.1 and the torchdiffeq library
> for differentiable ODE integration. Source code for model training, evaluation, and reproduction of
> all experiments reported in this paper will be made available upon publication at
> https://github.com/[anonymized]/PhysMel. Pre-computed foundation model embeddings (UNI and scGPT)
> and cross-validation fold assignments will be provided to facilitate exact reproduction. The
> CIBERSORTx web portal used for immune cell deconvolution is publicly accessible at
> https://cibersortx.stanford.edu/.

**5.4 Citation.**

```bibtex
@article{physmel,
  title   = {Physics-Constrained World Models for Personalized Melanoma Metastasis Risk
             Stratification: Integrating Tumor Microenvironment Dynamics with Foundation Model
             Reasoning},
  journal = {npj Digital Medicine},
  year    = {2026}
}
```

#!/usr/bin/env bash
set -euo pipefail

cat <<'NOTES'
PhysMel consumes pre-computed foundation-model embeddings, not raw slides.

Real cohorts (download separately, respecting each license):
  TCGA-SKCM   https://portal.gdc.cancer.gov/projects/TCGA-SKCM   (GDC Release 40, NIH GDS Policy)
  GSE65904    https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65904
  GSE19234    https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19234
  GSE72056    https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72056
  CIBERSORTx  https://cibersortx.stanford.edu/   (LM22 deconvolution)

Per-slide pipeline to produce embeddings:
  1. tessellate each whole-slide image into 256x256 patches at 20x
  2. drop background with Otsu thresholding on the HSV saturation channel (< 0.15)
  3. encode retained patches with a frozen UNI (or CONCH) encoder -> 768-d vectors
  4. encode the top-2000 variable genes with a frozen scGPT encoder -> 512-d CLS vector
  5. deconvolve bulk RNA-seq with CIBERSORTx (LM22) and aggregate compartments
  6. store the arrays in a single .npz (keys: path_patches, gen_embedding) and point
     a config at it via data.manifest_path

Without a manifest the package draws a deterministic structured-synthetic cohort so the
pipeline and tests run offline. Generate one cached synthetic manifest with:

  python - <<'PY'
import numpy as np
from physmel.namelist.reader import load_experiment
from physmel.forecast.assemble import prepare_cohort
cfg = load_experiment("configs/experiment/main.json", use_env=False)
enc = prepare_cohort(cfg, cfg.train.seeds[0])
np.savez("cache/tcga_skcm_synthetic.npz",
         path_patches=enc.path_patches, gen_embedding=enc.gen_embedding)
PY
NOTES

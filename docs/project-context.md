# Project Context

This file fixes the canonical metadata for the PhysMel code release and is the single source of
truth for every configuration default and dataset reference used elsewhere in the repository.

    project_name       : physmel                                  [HIGH]
    domain             : computational oncology — melanoma        [HIGH]
                         metastasis risk stratification via a
                         physics-constrained tumor-immune ODE
                         world model over histopathology +
                         transcriptomics
    framework          : PyTorch 2.1 + torchdiffeq (Dormand-      [HIGH]
                         Prince / dopri5); frozen foundation-model
                         encoders UNI / CONCH (pathology) and
                         scGPT (genomics)
    venue              : npj Digital Medicine                     [HIGH]
    primary_datasets   : 4 cohorts + CIBERSORTx portal (see §6)   [HIGH]
    compute_target     : 1x NVIDIA A100 40GB; ~10 GPU-h total     [HIGH]
    hparams_reference  : Methods §4.4, §4.5, §4.7                 [HIGH]
    supp_path          : none                                     [HIGH]
    extra_signals      : no released checkpoints; precomputed
                         embeddings + fold assignments promised;
                         no algorithm boxes; 7-parameter ODE;
                         inline supplementary tables S1-S8

    NEEDS_USER_DECISION: 0

## 1. project_name
`physmel`. Derived from the model name PhysMel used throughout the manuscript (Abstract,
contributions, Methods). Confidence HIGH.

## 2. supp_path
`none`. The manuscript references supplementary tables S1-S8 inline (architecture robustness S1,
5-year AUC ablation S2, CIBERSORTx vs single-cell correlation S3, lambda sensitivity S4, compute
S7, family-wise permutation results and top-five disagreements S8) but no standalone supplementary
document accompanies the main text. Confidence HIGH.

## 3. domain
Computational oncology, specifically melanoma metastasis risk stratification framed as survival
prediction (overall survival and metastasis-free survival) from single-timepoint whole-slide
histopathology and bulk transcriptomics, using a physics-constrained tumor-immune dynamical world
model. Sources: Abstract; Introduction §1; Methods §4.1. Confidence HIGH.

## 4. framework
PyTorch 2.1 with the torchdiffeq library for differentiable ODE integration via the Dormand-Prince
adaptive-step solver. Foundation-model encoders are frozen UNI (Vision Transformer-Large) or CONCH
for pathology and scGPT for genomics. Sources: Methods §4.7 (Implementation details); Code
availability statement. Confidence HIGH.

## 5. venue
npj Digital Medicine. Inferred from the structured manuscript format and the explicit references to
work "published in this journal" pointing to npj Digital Medicine entries (the prostate digital twin
and the hybrid prognostication paper). Confidence HIGH.

## 6. primary_datasets
1. TCGA-SKCM (primary benchmark). N = 470 (448 with complete four-modality data + 22 with imputed
   wild-type mutation status). Source: Genomic Data Commons portal,
   https://portal.gdc.cancer.gov/projects/TCGA-SKCM, GDC Data Release 40, accessed January 2026.
   License/access: NIH Genomic Data Sharing Policy (open tier for expression and clinical;
   controlled tier for raw sequence). Matched whole-slide H&E images, bulk RNA-seq FPKM, clinical
   features, somatic mutation calls, OS and MFS endpoints. Approximately 85% metastatic tissue;
   transcriptomic subtypes immune ~51%, keratin ~31%, MITF-low ~18%.
2. GSE65904 (external validation). N = 214. Illumina HumanHT-12 V4.0 microarray gene expression with
   overall survival. Source: NCBI GEO,
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65904. Public. Genomics-only.
3. GSE19234 (exploratory validation). N = 44. Affymetrix gene expression array with survival.
   Source: NCBI GEO, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19234. Public.
4. GSE72056 (TME reference). Single-cell RNA-seq, 4,645 cells from 19 patients. Source: NCBI GEO,
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72056. Public. Used as ground truth for
   validating CIBERSORTx immune-fraction estimates.

CIBERSORTx immune deconvolution (LM22 signature matrix, 22 immune cell types) was performed through
the public web portal, https://cibersortx.stanford.edu/. No private or clinical data were used.

## 7. compute_target
Single NVIDIA A100 (40 GB). Foundation-model embeddings were precomputed and cached: UNI patch
embedding extraction ~2.5 GPU-hours for all 470 whole-slide images (mean ~8,200 patches per slide);
scGPT expression encoding ~0.3 GPU-hours; world-model training ~1.5 GPU-hours per cross-validation
fold. Approximate full-pipeline cost ~10 GPU-hours versus <1 hour for static baselines. Source:
Methods §4.7; Discussion. Confidence HIGH.

## 8. hparams_reference
Methods §4.7 (Implementation details), §4.5 (Training objective), §4.4 (trajectory features).
AdamW optimizer, learning rate 1e-4, weight decay 1e-5, cosine annealing over 200 epochs with a
10-epoch linear warmup. Batch size 32, gradient accumulation 1, world size 1. Latent dimension
d = 128 (~98,000 trainable world-model parameters, frozen encoders excluded). Neural residual MLPs:
2 layers, 64 hidden units, GELU. Prediction horizon T_max = 365 days integrated at 100 uniformly
spaced points. Loss weights lambda_p = 0.1, lambda_r = 0.01 (selected by grid search over
lambda_p in {0.01,0.1,1.0,10.0}, lambda_r in {0.001,0.01,0.1}). Five seeds: 42, 123, 456, 789, 1024.
UNI patch size 256x256 at 20x magnification yielding 768-d patch embeddings; scGPT top 2,000
variable genes yielding a 512-d CLS embedding. Confidence HIGH.

## 9. extra_signals
- No released checkpoints; the manuscript promises precomputed foundation-model embeddings and
  cross-validation fold assignments upon publication.
- No numbered algorithm boxes; the method is specified through equations 1-9.
- Supplementary content is inline tables S1-S8 (no standalone file).
- The ODE carries seven biological rate parameters {r, K, k, alpha, beta, delta, gamma}.
- A figure-vs-text discrepancy on the trajectory-feature dimension (four named features in the
  framework figure versus the concatenated dimension d+7 in §4.4) is reconciled in
  `deviations.md`.
- No fairness or ethics section imposing additional engineering constraints beyond the standard
  public-data ethics declaration.

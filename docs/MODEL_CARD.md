# Model card

## Purpose

A student replication of the paper *"Feature-aggregated attention U-Net (FAU-Net) for kidney and
kidney tumor segmentation in CT images"* (Iftikhar et al., Discover Computing 2026), applied to
the KiTS23 dataset, and wrapped in a small web service. **Research use only. Not a medical device,
not validated for clinical care, not a diagnosis.**

## Task

2D axial CT slice segmentation into four classes: 0 background, 1 kidney, 2 tumor, 3 cyst.

## Models

| Name | Modules | Role |
|---|---|---|
| `full_cos` | CCA + MFF + SAM | Replication of the paper's FAU-Net (first training recipe) |
| `fau_resnet34` | ResNet34 encoder (ImageNet-pretrained) + CCA on the skips + MFF + SAM in the decoder | Best model, default (a modified FAU-Net). Same training recipe as `v3`; predictions are averaged with the mirrored slice |
| `v3` | ResNet34 encoder (ImageNet-pretrained) + U-Net decoder | Best model, default. Retrained with augmentation, Dice+CE loss, balanced sampling, EMA weights; predictions are averaged with the mirrored slice |
| `full_v2` | CCA + MFF + SAM | Same architecture, retrained with contrast/shape augmentation, class-weighted CE + Dice loss and tumor/cyst oversampling (default) |
| `baseline_cos` | none (plain U-Net) | Ablation baseline |
| `cca_cos` | CCA | Ablation |
| `cca_mff_cos` | CCA + MFF | Ablation |

All four use the same U-Net backbone (32/64/128/256 channels, 512 bottleneck), the same data and
the same training settings: Adam, learning rate 1e-3 decayed to 1e-5 with a cosine schedule,
weight decay 1e-4, batch size 16, 30 epochs, mixed precision, seed 42, loss = 0.5 weighted
cross-entropy + 0.5 soft Dice. The weights used are the best-validation epoch (`best.pt`).

The MFF module follows our own reading of the paper: per-level 1x1 convolutions, resize, softmax
weighted sum, injected at the full-resolution decoder stage. The authors' exact wiring may differ.

## Data and preprocessing

- KiTS23, 489 labelled cases; patient-wise split 60:20:20 stratified by cyst presence
  (train 294, validation 98, test 97 cases), seed 42.
- Only slices containing kidney, tumor or cyst are used; CT window -100 to 300 HU scaled to 0..1;
  resized to 256 x 256.

## Results

Validation (best epoch, used to choose `best.pt`):

| Model | Best validation mean Dice |
|---|---|
| `full_cos` | 0.7742 (epoch 26); kidney 0.92, tumor 0.80, cyst about 0.55 to 0.59 |
| `baseline_cos` | 0.7727 |

All four variants fell between 0.765 and 0.776 on validation, i.e. they were tied.

Held-out test set (97 patients): `baseline_cos` had the best mean Dice, 0.674; adding the paper's
modules did not improve the test score, and `cca_mff_cos` was significantly worse than the baseline.
Test results (6,961 slices, per-class Dice pooled over all test slices):

| Model | Kidney | Tumor | Cyst | Mean | Tumor false alarms on tumor-free slices |
|---|---|---|---|---|---|
| `fau_resnet34` + flip averaging (default) | 0.937 | 0.824 | 0.470 | 0.744 | 3.9% |
| `v3` + flip averaging | 0.937 | 0.812 | 0.438 | 0.729 | 2.7% |
| `full_v2` (final epoch) | 0.933 | 0.811 | 0.352 | 0.699 | 5.9% |
| `baseline_cos` | 0.921 | 0.781 | 0.320 | 0.674 | 7.6% |
| `full_cos` | 0.921 | 0.715 | 0.348 | 0.661 | 7.8% |
| `cca_cos` | 0.912 | 0.643 | 0.372 | 0.642 | 7.7% |
| `cca_mff_cos` | 0.920 | 0.528 | 0.318 | 0.589 | 8.7% |

"Tumor false alarm" = share of slices with no tumor or cyst in the ground truth where the model
predicts more than 50 tumor pixels. Cyst is the weakest class (rare, small, easily confused).
Test scores are lower than validation scores. The test score is the honest figure to quote.

## Known limitations

- The weakest classes are tumor and especially cyst; small lesions are often missed and tumor and
  cyst are sometimes confused.
- One training run (one seed) per model, so small differences between models are not reliable.
- 2D slices only, 256 x 256 resolution; trained only on slices that contain a kidney, so slices
  without a kidney can produce false positives.
- Trained on KiTS23 only; no external validation on other scanners or hospitals.
- Input must be a windowed PNG/JPG slice; DICOM and 3D volumes are not supported.

## Safe use

Outputs are a research demonstration. They must not be used for diagnosis, triage or treatment.
Before any real use this would need DICOM/3D support, external validation, clinical governance and
regulatory approval.


### `v3` results by slice type (test set, flip averaging)

| Slice contains (ground truth) | Slices | Dice kidney / tumor / cyst | Slices with a wrong extra class (>50 px) |
|---|---|---|---|
| kidney only | 3760 | 0.96 / - / - | 2.9% |
| kidney + tumor | 1764 | 0.91 / 0.84 / - | 6.6% |
| kidney + tumor + cyst | 269 | 0.89 / 0.75 / 0.56 | 0.0% |
| kidney + cyst | 634 | 0.92 / - / 0.46 | 27.9% |
| tumor only (no kidney) | 192 | - / 0.86 / - | 22.9% |
| cyst only (no kidney) | 40 | - / - / 0.61 | 30.0% |

Known limits: cyst is the weakest class (rare, and often labelled as tumor); the kidney+cyst row shows
a cyst being called tumor on about 28% of those slices. Validation scores (about 0.80 mean Dice) are higher
than test scores (0.73): quote the test numbers. Extra post-processing (confidence thresholds, region
voting, ensembling with `full_v2`) was tried on validation and did not improve the test mean, so it is not used.


### FAU modules on the pretrained backbone (`fau_resnet34` vs `v3`)

Same ResNet34 encoder, same training recipe, one run each. Adding CCA, MFF and SAM gave +0.012 tumor,
+0.032 cyst and +0.015 mean Dice on the test set, with slightly more false tumor/cyst on plain-kidney
slices (3.9% vs 2.7%). With one run per model the difference is small and may partly be run-to-run noise
(cyst scores vary a lot between runs). Averaging the two models did not help (mean 0.736).


### Model names

| Name on the page | Internal / weights file | Architecture |
|---|---|---|
| v4 - FAU-ResNet34 (default) | `fau_resnet34.pt` | pretrained ResNet34 encoder + CCA, MFF, SAM + U-Net decoder (24.5 M parameters) |
| v3 - ResNet34-UNet | `v3.pt` | pretrained ResNet34 encoder + plain U-Net decoder (24.4 M) |
| v2 - FAU-Net (retrained) | `full_v2.pt` | original FAU-Net (CCA, MFF, SAM, 7.8 M) with the improved training recipe |
| v1 - FAU-Net (paper replication) | `full_cos.pt` | original FAU-Net, first training recipe |
| Ablation - U-Net baseline / + CCA / + CCA + MFF | `baseline_cos.pt`, `cca_cos.pt`, `cca_mff_cos.pt` | FAU-Net with modules switched off |

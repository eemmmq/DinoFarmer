# DinoFarmer

**DinoFarmer: A DINOv3 Framework with Multi-Layer Feature Aggregation and Cascade
Decoding for Fine-Grained Farmland Segmentation**

This repository provides the model and a **validation-selected rerun protocol**
for FGFD and the five provincial subsets of FarmSeg-VL used in the manuscript
(called FIT in the submitted draft). The experiment runner uses DINOv3 ViT-L/16,
ordinary QKV LoRA, weighted multi-layer aggregation (WLMA), and a weighted-sum
cascade decoder (WSCD) with DySample. It uses the zero-based block indices
`[4, 8, 16, 23]`. The earlier `DinoFarmer()` Python API still defaults to
the ViT-B/16 M6 model; it is not the paper model.

**Scope:** This protocol differs from the archived runs behind the submitted
tables. It freezes all choices on validation data before test evaluation.
Scores from the submitted draft are not reference outputs for this release.
The training entry point covers DinoFarmer, its module ablations, and its LoRA
rank sweep. It does not rerun or reproduce the nine third-party baseline columns.
See [manuscript mapping and limitations](reproduction/manuscript.md).

## 1. Set up the environment

The smoke checks used Python 3.10, PyTorch 2.8.0, torchvision 0.23.0, CUDA 12.8,
and an RTX 5060 Ti 16 GB on Ubuntu/WSL. Use a BF16-capable NVIDIA GPU and a
compatible NVIDIA driver. Examples below use Bash from the repository root.

```bash
git clone https://github.com/eemmmq/DinoFarmer.git
cd DinoFarmer
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

mkdir -p weights data
curl --fail --location --retry 3 \
  'https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/resolve/main/model.safetensors' \
  --output weights/dinov3-vitl16.safetensors
sha256sum weights/dinov3-vitl16.safetensors
```

The SHA-256 must be
`45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941`.
The runner checks it before loading. The weights are distributed by
[timm](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m)
and subject to the DINOv3 license.

## 2. Obtain the datasets

- **FGFD:** Use the **original** color-label release in the
  [DBBANet dataset instructions](https://github.com/Henryjiepanli/DBBANet#fine-grained-farmland-dataset-fgfd)
  ([Google Drive archive](https://drive.google.com/file/d/1a1VITPNBl6q10eALcdFwJ1eu8XxHa7H0/view)).
  Extract the RAR with a RAR-capable tool. For `--data-root`, use the directory
  directly containing `train/img`, `val/img`, `test/img`, and the corresponding
  `label` directories. The examples assume that directory is `data/fgfd`.
  Do not use the separately distributed binary archive for the byte audit.
- **FIT provincial subsets:** Download the image-and-mask release
  (`FarmSeg-VL_new.zip`) from the [FarmSeg-VL data record](https://doi.org/10.5281/zenodo.15860191),
  described in [Tao et al. (2025)](https://essd.copernicus.org/articles/17/4835/2025/).
  Extract the outer ZIP and its `train.zip` and `test.zip` archives. Use the
  directory directly containing `train/img`, `train/lbl`,
  `test/<agro-region>/img`, and `test/<agro-region>/lbl` as `--data-root`.
  The examples assume `data/farmseg`. Keep filenames and agro-region
  subdirectories unchanged. No province folders need to be created; the
  manifests refer to the original paths. Captions and the upstream validation
  archive are not used.

Download data from the publishers under their respective terms; no imagery,
masks, or pretrained weights are redistributed in this repository.

For the nested FarmSeg-VL release, only the train and test archives are needed:

```bash
mkdir -p data/farmseg data/farmseg-archives
unzip FarmSeg-VL_new.zip train.zip test.zip -d data/farmseg-archives
unzip data/farmseg-archives/train.zip -d data/farmseg
unzip data/farmseg-archives/test.zip -d data/farmseg
```

| Case | Train | Validation | Test | Fixed-rank example |
|---|---:|---:|---:|---:|
| `fgfd` | 2,083 | 263 | 260 | 8 |
| `guangdong` | 1,006 | 53 | 152 | 16 |
| `hunan` | 1,396 | 74 | 211 | 16 |
| `ningxia` | 1,097 | 58 | 166 | 4 |
| `yunnan` | 1,130 | 60 | 171 | 16 |
| `anhui` | 1,330 | 70 | 201 | 4 |

FGFD uses the published train/validation/test folders. For each FIT province,
we preserve the original provincial test membership and reserve about 5% of
that province's original training tiles for validation (fixed NumPy
`RandomState(42)` permutation of filename-sorted training pairs). These are
within-province experiments, not province-held-out transfer. The
[`reproduction/splits/`](reproduction/splits/) CSVs specify exact membership
and order, independent of the training seed. All RGB inputs are normalized
with ImageNet statistics. Labels are binarized as nonzero foreground;
FGFD uses the grayscale conversion of its color masks, while indexed
FarmSeg-VL masks use palette indices.

## 3. Audit, train, then evaluate

```bash
CASE=fgfd
DATA=data/fgfd
WEIGHTS=weights/dinov3-vitl16.safetensors
RUN=runs/$CASE/full

python -m reproduction audit --case "$CASE" --data-root "$DATA"
python -m reproduction smoke --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS"
python -m reproduction train --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS" --output "$RUN"
python -m reproduction evaluate --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS" \
  --checkpoint "$RUN/best.pt" --output "$RUN/test.json"
```

For a FIT province, change `CASE` to its identifier in the table and `DATA`
to `data/farmseg`; then set `RUN` again. The audit verifies the file count and
byte fingerprint of each split. A mismatch indicates missing files, a wrong
root, or different archive contents. The smoke command runs two short
training steps and one validation batch; its numbers are not reported results.

Training uses 512 x 512 inputs, 50 epochs, seed 42, batch size 4, four workers,
BF16, and gradient checkpointing for LoRA. AdamW uses base LR **`1e-4`**,
betas (0.9, 0.95), weight decay 0.05, 5% linear warmup followed by cosine decay,
and gradient-norm clipping at 1.0. The loss is binary cross-entropy plus
foreground Dice. The training loader uses horizontal and vertical flips,
90-degree rotations, and color jitter. The runner saves the **first epoch
with the best validation foreground IoU**. Neither `train` nor `smoke`
loads test pixels. Keep `--batch-size`, `--workers`, and the environment
fixed across compared runs; lowering the batch size changes the training
recipe and should be reported.

Outputs are `config.json`, `history.json`, `best_validation.json`, `best.pt`,
and `completed.json`. The separate evaluation command checks the completed
run and best-checkpoint hash, instantiates a fresh model, and scores the
full test split. Metrics are fractions: multiply by 100 for table values.
IoU, Precision, Recall, and F1 use global foreground pixel counts at a
probability threshold strictly greater than 0.5; mIoU averages foreground
and background IoU. BoundaryF1 uses a three-pixel tolerance. Test results
should not be used to change the rank, architecture, threshold, or checkpoint.
Different GPUs and kernels can produce small numerical differences.

## 4. Rank sensitivity and module ablations

The table's example ranks can be used as fixed settings. To **select** a rank
for a revised benchmark, train all five ranks for a case, rank them by
validation IoU, and then evaluate the winner. The smallest rank breaks a tie.
Repeat for all six cases, using the same options for all ranks:

```bash
for rank in 0 2 4 8 16; do
  python -m reproduction train --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS" \
    --rank "$rank" --output "runs/$CASE/rank/r$rank" || exit 1
done
BEST="$(python -m reproduction select-rank --case "$CASE" --runs "runs/$CASE/rank")" || exit 1
python -m reproduction evaluate --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS" \
  --checkpoint "$BEST" --output "runs/$CASE/rank/test.json"
```

A rank of zero disables LoRA. For the FGFD and Guangdong module ablations,
fix the rank and training settings in advance. Run the four variants using
`--variant baseline`, `--variant wlma-only`, `--variant wscd-only`, and
`--variant full`. Each variant needs its own output directory:

```bash
for variant in baseline wlma-only wscd-only full; do
  run="runs/$CASE/ablation/$variant"
  python -m reproduction train --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS" \
    --variant "$variant" --output "$run" || exit 1
done
for variant in baseline wlma-only wscd-only full; do
  run="runs/$CASE/ablation/$variant"
  python -m reproduction evaluate --case "$CASE" --data-root "$DATA" --weights "$WEIGHTS" \
    --checkpoint "$run/best.pt" --output "$run/test.json" || exit 1
done
```

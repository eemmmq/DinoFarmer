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

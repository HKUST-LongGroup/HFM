# Path-Decoupled Hyperbolic Flow Matching for Few-Shot Adaptation

**ICML 2026**

Lin Li, Ziqi Jiang, Gefan Ye, Zhenqi He, Jiahui Li, Jun Xiao, Kwang-Ting Cheng, and Long Chen

[**Paper**](https://proceedings.mlr.press/v306/li26bt.html) · [**arXiv**](https://arxiv.org/abs/2602.20479) · [**Dataset preparation**](DATASETS.md)

PyTorch implementation of **HFM**, a framework for few-shot visual recognition that transports image features toward textual prototypes in hyperbolic space.

## Overview

Euclidean flow matching can suffer from entangled transport paths when aligning visual features with class semantics. HFM uses the Lorentz model of hyperbolic space to construct structured, class-specific transport paths through three stages:

1. **Centripetal hyperbolic alignment** establishes a hierarchy with textual prototypes near the origin and visual features farther from the origin, using contrastive and entailment objectives.
2. **Path-decoupled flow matching** learns a tangent velocity field with step-wise geodesic consistency and inter-class contrastive supervision.
3. **Diameter-based adaptive stopping** terminates transport using the semantic scale of the text prototypes and aggregates predictions along the trajectory.

The code supports CLIP-LoRA, CoOp, CoCoOp, and CLIP-Adapter with HFM across 11 few-shot recognition datasets.

## Installation

The code uses **Python 3.10**, **PyTorch 2.3.0**, and **torchvision 0.18.0**. A Linux environment with an NVIDIA GPU and a compatible CUDA driver is required by the current implementation.

From the repository root:

```bash
conda create -n hfm python=3.10 -y
conda activate hfm
pip install -r requirements.txt
```

The CLIP implementation is included in `clip/`. Pretrained CLIP weights are downloaded automatically on first use to `~/.cache/clip`. To use another cache directory:

```bash
export CLIP_DOWNLOAD_ROOT=/path/to/clip-weights
```

## Datasets

Follow [DATASETS.md](DATASETS.md) to download the images and prepare the required annotations and train/validation/test splits. Set `ROOT_PATH` to their common parent directory.

The dataset identifiers and directory names expected by the loaders are:

| Dataset | Identifier | Directory under `ROOT_PATH` |
| --- | --- | --- |
| FGVC Aircraft | `fgvc` | `fgvc_aircraft_data/` |
| EuroSAT | `eurosat` | `EuroSAT/` |
| Describable Textures | `dtd` | `dtd/` |
| SUN397 | `sun397` | `sun397/` |
| UCF101 | `ucf101` | `ucf101/` |
| Stanford Cars | `stanford_cars` | `stanford_cars/` |
| ImageNet | `imagenet` | `imagenet2012/` |
| Oxford Flowers | `oxford_flowers` | `oxford_flowers/` |
| Food101 | `food101` | `food-101/` |
| Oxford Pets | `oxford_pets` | `oxford_pets/` |
| Caltech101 | `caltech101` | `caltech-101/` |

Directory names are case-sensitive. In particular, the ImageNet loader expects `imagenet2012/images/train/` and `imagenet2012/images/val/`; the SUN397 loader expects images under `sun397/SUN397/SUN397/`.

## Quick start

The following example trains and evaluates **16-shot HFM with CLIP-LoRA on DTD**:

```bash
export ROOT_PATH=/path/to/few-shot-learning-dataset
export CUDA_VISIBLE_DEVICES=0
export DATASETS="dtd"
export MODEL=meru
export BACKBONE="ViT-B/16"
export SHOTS=16
export SEEDS="1"

# Stage 1: train the hyperbolic alignment model.
bash sh/train.sh

# Stage 2: train the path-decoupled flow network.
bash sh/hfm_train_wContra.sh

# Stage 3: evaluate with diameter-based adaptive stopping.
bash sh/test.sh
```

Alternatively, run all three stages in sequence:

```bash
bash sh/run_all.sh
```

Keep the model, backbone, dataset, shots, seed, and output settings consistent across stages. The scripts stop immediately if a stage fails. Preview the resolved commands without starting training:

```bash
DRY_RUN=1 bash sh/run_all.sh
```

## Checkpoints

Checkpoints for the experiments reported in our paper are available on [Hugging Face: Mukti233/HFM-checkpoints](https://huggingface.co/Mukti233/HFM-checkpoints).

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{li2026hfm,
  title     = {Path-Decoupled Hyperbolic Flow Matching for Few-Shot Adaptation},
  author    = {Li, Lin and Jiang, Ziqi and Ye, Gefan and He, Zhenqi and
               Li, Jiahui and Xiao, Jun and Cheng, Kwang-Ting and Chen, Long},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {67656--67669},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/li26bt.html}
}
```

## Acknowledgments

This implementation builds on [FMA](https://github.com/HKUST-LongGroup/FMA), [CLIP](https://github.com/openai/CLIP), [CLIP-LoRA](https://github.com/MaxZanella/CLIP-LoRA), [CoOp](https://github.com/KaiyangZhou/CoOp), [CoCoOp](https://github.com/KaiyangZhou/CoOp), [CLIP-Adapter](https://github.com/gaopengcuhk/CLIP-Adapter), [MERU](https://github.com/facebookresearch/meru), and the [MAR](https://github.com/LTH14/mar) network architecture. We thank the authors for their research and open-source contributions.

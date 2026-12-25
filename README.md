<h1 align="center">FreeAct: Demonstration-Free Robot Adaptation<br>via Action-Grounded Generated Videos</h1>

<p align="center"><strong>NeurIPS 2026</strong></p>

<p align="center">
  Zhe-Han Mo · Jia-Ning Li · Jiaxi Song · Meng-Hao Guo · Shi-Min Hu<sup>*</sup><br>
  BNRist, Department of Computer Science and Technology, Tsinghua University<br>
  <sub><sup>*</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://freeact.pages.dev/FreeAct.pdf"><b>Paper PDF</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.40406"><b>arXiv</b></a> &nbsp;·&nbsp;
  <a href="https://freeact.pages.dev/"><b>Project Page</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Mo-ZheHan/FreeAct"><b>Models</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data"><b>Data</b></a>
</p>

<p align="center"><img src="assets/vla_architecture.png" width="90%" alt="FreeAct VLA pretraining and deployment adaptation"></p>

## Overview

FreeAct adapts a pretrained vision-language-action (VLA) policy to a new environment without target-domain expert demonstrations. A physically grounded latent action model (LAM) pseudo-labels generated videos of the target tasks with latent action tokens, and the policy is trained on these tokens together with source-domain action supervision.

This repository is the PyTorch implementation of all three training stages, self-evolution training, policy inference and the latent action analysis. A [Jittor implementation](https://github.com/Mo-ZheHan/FreeAct-Jittor) of inference and analysis is also available.

## Installation

Tested on Linux with Python 3.11, CUDA 12.8 and NVIDIA RTX 4090 GPUs. Dependencies are pinned in `uv.lock` and installed with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/Mo-ZheHan/FreeAct.git
cd FreeAct
uv sync --frozen   # add --extra train (stages 2–3) and/or --extra judge (MLLM judge) to this command
source .venv/bin/activate
```

## Quick start

```bash
hf download Mo-ZheHan/FreeAct --include 'stage3/*' --local-dir checkpoints/FreeAct
```

```python
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as F

from freeact.vla.inference import load_vla_model

policy = load_vla_model("checkpoints/FreeAct/stage3")
image = F.pil_to_tensor(Image.open("image.png").convert("RGB")).float() / 255
with torch.autocast("cuda", torch.bfloat16):
    action = policy.select_action({"observation.images.image": image[None], "task": ["<instruction>"]})
```

The policy takes an agent-view image, oriented as in the LIBERO demonstrations of [FreeAct-Data](https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data), and an instruction, and returns the first action of the predicted chunk with shape (1, 7), in the robot base frame: end-effector translation and rotation deltas and a gripper command (1 = open, 0 = closed).

## Model zoo

Checkpoints are hosted at [Mo-ZheHan/FreeAct](https://huggingface.co/Mo-ZheHan/FreeAct).

| Checkpoint | Description |
|---|---|
| [`lam/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/lam) | Stage-1 latent action model |
| [`stage2/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/stage2) | Stage-2 pretrained VLA |
| [`stage3/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/stage3) | Adapted policy |
| [`self_evolve/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/self_evolve) | Self-evolved policy |
| [`self_evolve_camera/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/self_evolve_camera) | Self-evolved policy, trained with the `libero_camera` data |
| [`self_evolve_bottle/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/self_evolve_bottle) | Self-evolved policy, trained with the `libero_bottle` data |
| [`baselines/univla/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/baselines/univla) | Stages 2–3 with the UniVLA tokenizer |
| [`baselines/lapa/`](https://huggingface.co/Mo-ZheHan/FreeAct/tree/main/baselines/lapa) | Stages 2–3 with the LAPA tokenizer |

## Data

The datasets use the LeRobot v3 format and are read from `data/`:

```bash
hf download Mo-ZheHan/FreeAct-Data --repo-type dataset --local-dir data
hf download Mo-ZheHan/droid --repo-type dataset --local-dir data/droid   # stages 1–2 and the latent action analysis only
```

| Dataset | Contents |
|---|---|
| [`droid/`](https://huggingface.co/datasets/Mo-ZheHan/droid) | DROID; `*_cam` splits include camera extrinsics |
| [`libero/`](https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data/tree/main/libero) | LIBERO demonstrations |
| [`generated/`](https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data/tree/main/generated) | Wan 2.6 generated videos of the target environments |
| [`self_evolution/`](https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data/tree/main/self_evolution) | Rollouts selected by the MLLM judge |

FreeAct-Data (about 8 GB) suffices for stage 3 and self-evolution. Stages 1–2 need all of DROID (about 235 GB); the latent action analysis needs only its calibrated splits (`--include '*_cam/*'`, about 100 GB).

## Training

Stages 2–3 need the `train` extra and at least two 24 GB GPUs on one node (DeepSpeed ZeRO-2).

```bash
hf download Mo-ZheHan/FreeAct --include 'lam/*' --local-dir checkpoints/FreeAct
hf download Mo-ZheHan/FreeAct --include 'stage2/*' --local-dir checkpoints/FreeAct

bash scripts/train_lam.sh           # stage 1: latent action model
bash scripts/train_stage2.sh        # stage 2: VLA pretraining
bash scripts/train_stage3.sh        # stage 3: adaptation
bash scripts/train_self_evolve.sh   # self-evolution with the released rollouts
```

Stages 2–3 read the previous stage from `LAM_CKPT` or `STAGE2_CKPT` (default: the downloaded checkpoints) and save to `outputs/<RUN_NAME>/<timestamp>/`; `NPROC`, `PER_DEVICE_BATCH` and `GLOBAL_BATCH_SIZE` set the GPU count and batch size, and other variables are documented in `scripts/_vla_common.sh`. Stage 1 is configured by `configs/lam.yaml` and writes to `outputs/lam/`. A short stage-3 smoke test:

```bash
NPROC=2 PER_DEVICE_BATCH=4 GLOBAL_BATCH_SIZE=8 RUN_NAME=smoke bash scripts/train_stage3.sh --max_steps 5 --save_strategy no
```

- **GradProj ablation:** `GRAD_PROJ=False RUN_NAME=stage3_no_gradproj bash scripts/train_stage3.sh`
- **Other self-evolution data:** `TARGET=libero_camera bash scripts/train_self_evolve.sh` (or `libero_bottle`)
- **Tokenizer baselines:** export `LAM_CKPT` as the [UniVLA](https://huggingface.co/qwbu/univla-latent-action-model) `lam-stage-2.ckpt` or [LAPA](https://huggingface.co/latent-action-pretraining/LAPA-7B-openx) `laq_openx.pt` tokenizer and keep it for both stages: run `scripts/train_stage2_baseline.sh`, then `scripts/train_stage3.sh` with `STAGE2_CKPT` set to the matching stage-2 checkpoint (e.g. the released `baselines/{univla,lapa}/stage2`).

### Self-evolution

To train on your own policy rollouts, score them with the MLLM judge and convert the selected ones:

```bash
export OPENAI_API_KEY=...   # any OpenAI-compatible multimodal API; see --base_url and --model
python -m freeact.selfevolve.judge --rollout_dir <rollout_dir> --top_k 5
python -m freeact.selfevolve.to_lerobot --rollouts <selected files of one task> --output data/rollouts/libero_<name>
```

Store the rollouts as `<rollout_dir>/<task>/<name>.hdf5`, one episode per file, in the LIBERO demonstration format at 20 fps with 256 × 256 images oriented as in FreeAct-Data. The judge lists the selected files of each task, relative to `<rollout_dir>`, in `<rollout_dir>/selected.json`. Convert each task into its own dataset (the name must contain `libero`, which selects the LIBERO data format) and train on them with `ROLLOUTS=rollouts/libero_<name>:5.0:True,... bash scripts/train_self_evolve.sh`.

## Latent action analysis

```bash
hf download Mo-ZheHan/FreeAct --include 'lam/*' --local-dir checkpoints/FreeAct
python -m freeact.analysis.extract --lam checkpoints/FreeAct/lam/lam.ckpt --name freeact
python -m freeact.analysis.linear_probe --names freeact
python -m freeact.analysis.nldr --names freeact
python -m freeact.analysis.umap_plot --names freeact
```

Extraction samples 50k training and 20k held-out frame pairs from the calibrated DROID splits; results are saved to `outputs/analysis`. To compare with UniVLA and LAPA, extract their tokenizers too and pass all names:

```bash
hf download qwbu/univla-latent-action-model lam-stage-2.ckpt --local-dir checkpoints/univla
hf download latent-action-pretraining/LAPA-7B-openx laq_openx.pt --local-dir checkpoints/lapa
python -m freeact.analysis.extract --lam checkpoints/univla/lam-stage-2.ckpt --name univla
python -m freeact.analysis.extract --lam checkpoints/lapa/laq_openx.pt --name lapa
python -m freeact.analysis.linear_probe --names freeact univla lapa
```

### Protocol

- **Data:** the calibrated DROID splits with the episode split of stage-1 training (`val_split` 0.002, seed 42). A sample is a frame pair 1 s apart with its camera-frame 7D action; 50,000 training and 20,000 held-out pairs are drawn with seed 42.
- **Latent:** the post-quantization codebook embeddings of the pair's tokens, concatenated. Images are 224 px for FreeAct and UniVLA and 256 px for LAPA.
- **Linear probe:** ridge regression on standardized latents and actions, with the regularization chosen from 20 values in [1e-4, 1e4] by 5-fold cross-validation on the training pairs.
- **NLDR:** 5,000 held-out samples, compared pairwise. The action distance sums the mean SmoothL1 distances of translation, rotation and gripper; the latent distance is L2.
- **UMAP:** the held-out latents with 15 neighbors, minimum distance 0.1 and spread 1.0.

Linear probing results reported in the paper (train / test; R² unless noted):

| | LAPA | UniVLA | FreeAct |
|---|---:|---:|---:|
| Total | 0.104 / 0.107 | 0.096 / 0.090 | 0.794 / 0.761 |
| Translation | 0.223 / 0.226 | 0.201 / 0.189 | 0.899 / 0.878 |
| Rotation | 0.013 / 0.014 | 0.016 / 0.013 | 0.711 / 0.660 |
| Gripper | 0.022 / 0.029 | 0.019 / 0.021 | 0.727 / 0.712 |
| Normalized MSE | 0.896 / 0.990 | 0.904 / 1.008 | 0.206 / 0.264 |

## Repository structure

```text
FreeAct/
├── configs/            # stage-1 LAM config and DeepSpeed ZeRO-2 config
├── scripts/            # training launchers, action statistics
└── freeact/
    ├── lam/            # stage 1: physically grounded latent action model
    ├── vla/            # stages 2–3: Qwen3-VL policy, continuous action head and training loop
    ├── tokenizers/     # FreeAct, UniVLA and LAPA latent action tokenizers
    ├── selfevolve/     # MLLM rollout scoring and conversion to LeRobot
    └── analysis/       # latent action analysis: feature extraction, linear probing, NLDR, UMAP
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{mo2026freeact,
  title     = {FreeAct: Demonstration-Free Robot Adaptation via Action-Grounded Generated Videos},
  author    = {Mo, Zhe-Han and Li, Jia-Ning and Song, Jiaxi and Guo, Meng-Hao and Hu, Shi-Min},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=wNWxVVntG2}
}
```

## Acknowledgements

This implementation builds on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [UniVLA](https://github.com/OpenDriveLab/UniVLA), [LAPA](https://github.com/LatentActionPretraining/LAPA), [LeRobot](https://github.com/huggingface/lerobot), [timm](https://github.com/huggingface/pytorch-image-models) and [DINOv3](https://github.com/facebookresearch/dinov3). We thank the authors of [DROID](https://droid-dataset.github.io/) for releasing their dataset, and [OpenVLA](https://github.com/openvla/openvla) and [IPEC-COMMUNITY](https://huggingface.co/IPEC-COMMUNITY) for the processed [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) demonstrations.

## License

This repository is released under the [Apache-2.0 License](LICENSE); the LAPA-derived code in `freeact/tokenizers/laq` keeps its [MIT License](freeact/tokenizers/laq/LICENSE). Adapted code and third-party models and data are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); in particular, `lam.ckpt` contains DINOv3 weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Checkpoints and data are released under the licenses on their Hugging Face cards.

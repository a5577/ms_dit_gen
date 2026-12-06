# MS-DiT

**Multi-Source Conditioned Diffusion Transformer with Adaptive Cross-Modal Gating**

Public repository: [https://github.com/a5577/ms_dit_gen](https://github.com/a5577/ms_dit_gen)

MS-DiT is a compact Diffusion Transformer for multi-source controllable image
generation on STL-10 at 64×64 resolution. The model combines:

- semantic class conditioning;
- structural edges represented by Sobel magnitude and Laplacian detail;
- low-frequency 8×8 color layouts;
- dual-source cross-attention with adaptive spatial-timestep gating;
- Rectified Flow training and 40-step midpoint ODE sampling.

## Repository contents

```text
ms_dit_gen/
├── model.py                 # DiT backbone, condition tokenizers, ACMG-DiT block
├── data.py                  # STL-10 loading and multi-source condition extraction
├── metrics.py               # PSNR, SSIM, edge/color metrics, FFD and CAS
├── train_and_eval.py        # training, EMA, ODE sampling and evaluation
├── visualize.py             # qualitative and feature-space visualizations
├── export_word.py           # course report export utilities
├── REPORT.md                # complete experiment report
├── outputs/
│   ├── figures/             # experiment figures
│   ├── summary.json         # aggregate ablation metrics
│   └── */metrics.json       # per-model metrics and training histories
└── MS_DiT_Course_Report_Transformer-DiT架构版.docx
```

## Results

All models are evaluated on the same 1,000 held-out STL-10 test images.

| Model | Params | PSNR ↑ | SSIM ↑ | Edge-r ↑ | Color-MAE ↓ | FFD ↓ | CAS ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DiT-Semantic | 7.36M | 9.81 | 0.1650 | 0.0526 | 0.2243 | 2.44 | 74.80%* |
| DiT-Sem+Edge | 9.47M | 11.97 | 0.3350 | 0.8345 | 0.1758 | 4.37 | 52.80% |
| DiT-Concat | 7.38M | 21.85 | 0.6875 | 0.9211 | 0.0160 | 1.24 | 63.20% |
| **MS-DiT** | **11.58M** | **22.16** | **0.6996** | **0.9227** | **0.0105** | **0.93** | **64.20%** |

\* The single-source baseline uses classifier-free guidance with scale 2.0.

## Setup

Python 3.10 or newer and an NVIDIA GPU are recommended.

```bash
pip install -r requirements.txt
```

## Data preparation

The large STL-10 cache, Parquet files, evaluation arrays and model weights are
excluded from Git. See [`data/README.md`](data/README.md) for the required
directory layout and the official STL-10 download link.

## Training and evaluation

Run the package from the directory that contains the cloned `ms_dit_gen`
folder:

```bash
python -m ms_dit_gen.train_and_eval \
  --data-dir ms_dit_gen/data \
  --output-dir ms_dit_gen/outputs \
  --epochs 60 \
  --batch-size 128 \
  --sample-steps 40
```

Select a subset of configurations with `--modes`, for example:

```bash
python -m ms_dit_gen.train_and_eval \
  --modes sem_only concat ms_dit \
  --data-dir ms_dit_gen/data \
  --output-dir ms_dit_gen/outputs
```

## Visualization

After model training and evaluation:

```bash
python -m ms_dit_gen.visualize \
  --data-dir ms_dit_gen/data \
  --output-dir ms_dit_gen/outputs
```

## Notes on excluded files

GitHub rejects individual files larger than 100 MB with the standard Git
workflow. This repository therefore excludes:

- `data/*.npz` and `data/*.parquet`;
- `outputs/**/*.pt`;
- `outputs/**/*.npz`;
- Python caches and local temporary files.

The code, report, figures, JSON metrics and training histories are included.

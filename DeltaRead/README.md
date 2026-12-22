# DeltaRead

Core implementation of visual-conditioned textual differential readout for image–text matching quality assessment.

## Files

- `model.py` — aligned differential features, last-four-layer Q/V LoRA, MLP, joint loss, and ablations.
- `backbone.py` — Qwen3-VL-8B/2B, Janus-Pro-7B (native Transformers checkpoint), GLM-4.1V-9B.
- `data.py` — AGIQA-3K, AIGCIQA2023, PKU-I2IQA, original MOS labels and fixed author split, metrics.
- `train.py` — within-dataset training, ablations, source-only cross-dataset transfer.
- `mechanism.py` — the five paper mechanism analyses.
- `config.json` — default Seed31 settings, 12 epochs, batch 8, image side 336.

## Usage

Use the original environment (PyTorch 2.5.1 CUDA 12.4, Transformers 4.57.x, NumPy, SciPy, Pillow, openpyxl, accelerate, safetensors, sentencepiece). Models and datasets are not bundled. The data root contains `Data/` and `Database/`. Use the existing author-fold files; for PKU supply `--i2i-data`, `--annotations`, and `--i2i-split` if necessary. An original plan can also be supplied with `--plan`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=0 python train.py --root /path/to/data-root \
  --model /path/to/Qwen3-VL-8B-Instruct --dataset AIGCIQA2023 \
  --out results/AIGCIQA2023/ours
```

Use `--dataset AGIQA-3K` or `PKU-I2IQA` for other datasets and `--model` for other supported backbones. `--seed` changes the training RNG only, preserving split31. For independent ablations, set `--variant` and a distinct output path.

| Experiment | Variant |
|---|---|
| T+V+ΔT | ours |
| V+ΔT / T+ΔT / T+V / T+V+T0 | no_text / no_visual / no_delta / concat_text |
| T0 / T / V / ΔT only | only_t0 / only_t / only_v / only_delta |
| Joint objective | freeze_lora / no_gap / no_anchor / score_only |
| Layer readout | mid_only / final_only |

For transfer, use the source dataset's Ours checkpoint with the same backbone and training configuration; target evaluation covers all target images without target fitting.

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --root /path/to/data-root \
  --model /path/to/Qwen3-VL-8B-Instruct --dataset AGIQA-3K \
  --source results/AIGCIQA2023/ours --out results/AIG_to_AGI
```

PLCC/SRCC are in `test_metrics.json`. The checkpoint is selected on DEV, not TEST.

## Mechanism analysis

```bash
CUDA_VISIBLE_DEVICES=0 python mechanism.py \
  --source results/AIGCIQA2023/ours --out results/mechanism
```

Use the actual Seed31 Qwen8B Ours checkpoint and its matching original plan; for a legacy training directory without plan.json, pass `--plan /path/to/original-plan.json` (and `--config` if necessary). Features are extracted once and cached. The original MLP predictions are checked before frozen-head attribution.

| Paper mechanism table | Output |
|---|---|
| 1. Score projection concentration (k50) | S1.json |
| 2. Low-rank score prediction | S2.json |
| 3. Within-prompt score-gap discrimination | S6.json |
| 4. Low-rank signed covariance attribution | S7.json |
| 5. Original frozen-head low-rank attribution | S10.json |

PCA is fitted on FIT, ridge regularization selected on DEV, and predictive metrics evaluated on TEST. The paper view uses k=8,16,32,64,128; full-rank and higher-rank diagnostics remain in the output. Signed covariance attribution shares are not probabilities. Original author folds need not be prompt-disjoint. Mid-only readout freezes the downstream adapters, as in the original implementation.

This compact package contains the recovered method and numerical analysis, not other-paper baseline implementations. No scores are hardcoded. It was checked using synthetic CPU data; full numerical GPU reproduction requires the original datasets, model weights, splits, checkpoints and compatible software. Keep actual experimental logs and predictions as separate research records.

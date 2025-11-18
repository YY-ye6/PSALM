# PSALM Repository Guidelines

## Project Architecture Overview

PSALM (Pixelwise SegmentAtion with Large Multi-Modal Model) is organized into a modular structure that separates core functionality, configurations, data, experiments, and utilities.

### Directory Structure

```
PSALM/
├── psalm/                    # Core Python package
│   ├── model/               # Model architectures and components
│   ├── train/               # Training loops and trainers
│   ├── eval/                # Evaluation entry points for various tasks
│   ├── mask_config/         # Mask decoder YAML configurations
│   ├── serve/               # Serving and inference utilities
│   ├── constants.py         # Project-wide constants
│   ├── conversation.py      # Conversation handling for multi-modal interactions
│   ├── mm_utils.py          # Multi-modal utility functions
│   └── utils.py             # General utilities
│
├── scripts/                 # Shell scripts and automation
│   ├── train*.sh            # Training launchers (stage-1, stage-2, finetuning)
│   ├── eval*.sh             # Evaluation runners (full/quick sweeps)
│   ├── *.sh                 # Other utility scripts (visualization, etc.)
│   └── train_mini.py        # Minimal training script for debugging
│
├── config/                  # Configuration files
│   ├── zero2_config.json    # DeepSpeed ZeRO-2 configuration
│   └── zero2.json           # Alternative ZeRO-2 config
│
├── datasets/                # Dataset builders and data symlinks
│   ├── build_*.py           # Dataset preparation scripts
│   ├── coco/                # COCO dataset symlink
│   └── PSALM_data/          # PSALM-specific data
│
├── checkpoint/              # Training checkpoints
│   ├── PSALM_refcoco/       # RefCOCO checkpoints
│   ├── PSALM_refcoco_plus_finetune/
│   └── PSALM_refcoco_mixed_finetune/
│
├── pretrained_models/       # Pretrained weights
│   └── model_final_*.pkl    # Detectron2/Mask2Former pretrained models
│
├── PSALM_model/             # Full PSALM model weights (Phi-based LMM)
│   ├── *.safetensors        # Model shards
│   ├── tokenizer files      # Tokenizer configurations
│   └── config.json          # Model configuration
│
├── PSALM_stage1/            # Stage-1 pretrained projector weights
│   └── mm_projector.bin     # Multi-modal projector checkpoint
│
├── test/                    # Testing infrastructure
│   ├── results/             # Test outputs and predictions
│   ├── run_single_test.sh   # Single dataset/split test runner
│   ├── run_all_tests.sh     # Comprehensive test suite
│   ├── test_refcoco.py      # RefCOCO test implementation
│   └── summarize_results.py # Result aggregation script
│
├── vis/                     # Visualization tools
│   ├── tools/               # Visualization utility scripts
│   │   ├── visualize_*.py   # Various visualization scripts
│   │   ├── vis_utils.py     # Shared visualization utilities
│   │   └── quick_visualize.py
│   ├── output/              # Visualization outputs
│   └── VISUALIZATION_README.md
│
├── tools/                   # Development and analysis tools
│   └── analysis/            # Analysis scripts
│       ├── plot_training_loss.py     # Training loss visualization (CN)
│       └── plot_training_loss_en.py  # Training loss visualization (EN)
│
├── assets/                  # Documentation assets and figures
│   ├── teaser.png           # Project teaser image
│   ├── training_loss_analysis.pdf
│   └── training_loss_analysis.png
│
├── logs/                    # Training and evaluation logs
│   ├── train_*.log          # Training logs (timestamped)
│   ├── finetune_*.log       # Finetuning logs
│   ├── eval_*.log           # Evaluation logs
│   └── test_*.log           # Test logs
│
├── docs/                    # Documentation
│   ├── INSTALL.md           # Installation instructions
│   ├── DATASET.md           # Dataset preparation guide
│   ├── GETTING_STARTED.md   # Quick start guide
│   ├── reports/             # Experiment reports and analyses
│   └── *.md                 # Other documentation (e.g., 重新训练建议.md)
│
├── deepspeed/               # DeepSpeed-specific configurations
│   └── launcher/            # Custom DeepSpeed launchers
│
├── .venv/                   # Virtual environment (gitignored except structure)
├── .git/                    # Git repository metadata
├── .idea/                   # IDE settings (PyCharm/IntelliJ)
│
├── AGENTS.md                # This file - AI agent guidelines
├── CLAUDE.md -> AGENTS.md   # Symlink for Claude Code
├── README.md                # Project README
├── LICENSE                  # Apache 2.0 License
├── pyproject.toml           # Python project configuration
├── uv.lock                  # UV package manager lockfile
├── .python-version          # Python version specification
├── .gitignore               # Git ignore rules
├── ENVIRONMENT_SETUP.md     # Environment setup guide
├── install_psalm_env.sh     # Environment installation script
└── setup_env.sh             # Quick environment setup script
```

## Module Organization Principles

### Core Package (`psalm/`)

**Purpose**: Contains all reusable Python code for model definition, training, evaluation, and serving.

- **`psalm/model/`**: Model architectures organized by component
  - `language_model/`: LLM backbones (e.g., Phi-based models)
  - `multimodal_encoder/`: Vision encoders (Swin Transformer, etc.)
  - `multimodal_projector/`: Cross-modal projection layers
  - `mask_decoder/`: Mask prediction heads (Mask2Former-based)
  - `datasets_mapper/`: Detectron2-style dataset mappers
  - `visual_prompt_module/`: Visual prompting components (e.g., context clustering)
  - `builder.py`: Model factory and initialization
  - `llava_arch.py`: LLaVA-style architecture implementation

- **`psalm/train/`**: Training infrastructure
  - `train.py`: Main training entry point (Stage-2 training)
  - `train_datasets.py`: Dataset definitions and loading logic
  - `llava_trainer.py`: Custom Trainer extending HuggingFace Trainer

- **`psalm/eval/`**: Task-specific evaluation scripts
  - `referring_segmentation.py`: RefCOCO/RefCOCO+/RefCOCOg evaluation
  - `instance_segmentation.py`: COCO instance segmentation
  - `panoptic_segmentation.py`: COCO panoptic segmentation
  - `semantic_segmentation.py`: ADE20K/Cityscapes semantic segmentation
  - `region_segmentation.py`: Region-based segmentation tasks
  - `eval_davis.py`: Video object segmentation (DAVIS)
  - `eval_grefcoco.py`: Generalized RefCOCO evaluation
  - `segmentation_evaluation/`: Evaluation utilities and metrics

- **`psalm/mask_config/`**: YAML configuration files for mask decoders
  - Configs are based on Detectron2/Mask2Former conventions
  - Reference these when adding new tasks or changing decoder architecture
  - Key configs: `maskformer2_swin_base_384_bs16_50ep.yaml`, `Base-COCO-InstanceSegmentation.yaml`

- **`psalm/serve/`**: Inference and serving utilities
  - `gradio_web_server.py`: Web UI for interactive demos
  - `cli.py`: Command-line inference interface
  - `model_worker.py`: Model serving worker

### Scripts (`scripts/`)

**Purpose**: Shell scripts for orchestrating training, evaluation, and visualization. These are NOT part of the installable package.

- **Naming convention**: `{action}_{dataset/task}_{variant}.sh`
  - Examples: `train_refcoco.sh`, `finetune_refcoco_plus.sh`, `eval_full.sh`
- **DeepSpeed configs**: Now live in `config/` directory (e.g., `config/zero2_config.json`)
- **Environment variables**: Always set `CUDA_VISIBLE_DEVICES`, `PYTORCH_CUDA_ALLOC_CONF`, `WANDB_PROJECT` in scripts
- **Best practice**: Copy and modify existing scripts rather than editing them directly for experiments

### Configuration Files (`config/`)

**Purpose**: Centralized location for training framework configurations (DeepSpeed, distributed training, etc.)

- **DeepSpeed configs**: `zero2_config.json`, `zero2.json`
- **DO NOT** put model architecture configs here (those go in `psalm/mask_config/`)

### Datasets (`datasets/`)

**Purpose**: Dataset preparation scripts and data storage/symlinks.

- **Dataset builders**: `build_*.py` scripts for converting raw datasets to PSALM format
- **Data storage**: `datasets/coco/`, `datasets/PSALM_data/` contain actual data or symlinks
- **Convention**: Keep data preprocessing separate from core package to avoid bloating the installation

### Checkpoints & Models

**Purpose**: Separate storage for different types of model weights.

- **`checkpoint/`**: Training checkpoints (incremental saves during training)
  - Organized by dataset/task: `PSALM_refcoco/`, `PSALM_refcoco_plus_finetune/`
  - Contains `checkpoint-{step}/` directories with optimizer states and model weights

- **`pretrained_models/`**: External pretrained weights (Detectron2, Mask2Former, etc.)
  - Example: `model_final_54b88a.pkl` (Mask2Former COCO-pretrained)

- **`PSALM_model/`**: Full PSALM model release (end-to-end trained weights)
  - HuggingFace format: `*.safetensors`, `config.json`, tokenizer files

- **`PSALM_stage1/`**: Stage-1 pretrained projector weights
  - Contains `mm_projector.bin` trained on image-text alignment

### Testing (`test/`)

**Purpose**: Automated testing and result tracking.

- **Test scripts**: `run_single_test.sh`, `run_all_tests.sh`, `test_refcoco.py`
- **Results**: `test/results/` contains prediction pickles, metrics `.txt` files, and logs
- **Convention**: All test outputs must be reproducible with scripts and logged with timestamps

### Visualization (`vis/`)

**Purpose**: Tools for visualizing predictions, attention maps, and qualitative results.

- **Utility scripts**: `vis/tools/visualize_*.py`, `vis/tools/vis_utils.py`
- **Outputs**: `vis/output/` for generated visualizations
- **Documentation**: `vis/VISUALIZATION_README.md` explains usage

### Tools (`tools/`)

**Purpose**: Development utilities not directly related to training/evaluation.

- **Analysis**: `tools/analysis/plot_training_loss.py` for loss curve analysis
- **Future additions**: Profiling, debugging, conversion scripts

### Assets (`assets/`)

**Purpose**: Static files for documentation (README images, figures, etc.)

- **DO NOT** put code or configs here
- Examples: `teaser.png`, `training_loss_analysis.pdf`

### Logs (`logs/`)

**Purpose**: Centralized training and evaluation logs.

- **Naming convention**: `{action}_{dataset}_{timestamp}.log`
  - Examples: `train_refcoco_20251106_210123.log`, `finetune_refcoco_mixed_20251117_202840.log`
- **Retention**: Keep recent logs for debugging; archive or delete old ones periodically

### Documentation (`docs/`)

**Purpose**: Comprehensive guides and reports.

- **Installation**: `INSTALL.md` (detailed setup), `ENVIRONMENT_SETUP.md` (quick setup)
- **Usage**: `GETTING_STARTED.md`, `DATASET.md`
- **Reports**: `docs/reports/` for experiment analyses and design decisions

---

## Build, Test, and Development Commands

### Installation

1. **Install dependencies** (editable mode):
   ```bash
   pip install -e .
   ```
   This installs the `psalm` package from `pyproject.toml` and makes it editable.

2. **Compile CUDA operators** (required for Mask2Former decoder):
   ```bash
   cd psalm/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops
   sh make.sh
   cd -  # Return to project root
   ```

3. **Alternative setup scripts**:
   - Quick setup: `bash setup_env.sh`
   - Full installation: `bash install_psalm_env.sh`

### Training

- **Stage-2 training** (main training):
  ```bash
  bash scripts/train.sh
  ```
  Requires: pretrained projector (`PSALM_stage1/mm_projector.bin`), Swin backbone, dataset JSONs.

- **Finetuning**:
  ```bash
  bash scripts/finetune_refcoco_plus.sh
  bash scripts/finetune_refcoco_mixed_v2.sh
  ```

- **Important environment variables**:
  - `CUDA_VISIBLE_DEVICES`: GPU selection
  - `PYTORCH_CUDA_ALLOC_CONF`: Memory management (e.g., `expandable_segments:True`)
  - `WANDB_PROJECT`: Weights & Biases project name

- **Best practice**: Copy scripts before modifying for new experiments.

### Evaluation

- **Single task evaluation** (direct Python call):
  ```bash
  python psalm/eval/referring_segmentation.py \
    --model_path checkpoint/PSALM_refcoco/checkpoint-7000 \
    --image_folder datasets/coco/train2014 \
    --question_file datasets/PSALM_data/refcoco/refcoco_val.json
  ```

- **Comprehensive evaluation** (all RefCOCO splits):
  ```bash
  bash scripts/eval_full.sh checkpoint/PSALM_refcoco/checkpoint-7000
  ```

- **Quick evaluation** (subset of splits):
  ```bash
  bash scripts/eval_quick.sh checkpoint/PSALM_refcoco/checkpoint-7000
  ```

### Testing

- **Single test** (one dataset/split):
  ```bash
  bash test/run_single_test.sh refcoco val checkpoint/PSALM_refcoco/checkpoint-7000
  ```
  Logs to `test/results/logs/`, outputs predictions to `test/results/`.

- **Full test suite** (all RefCOCO/+/g splits):
  ```bash
  bash test/run_all_tests.sh
  ```
  Generates summary in `test/results/summary.txt`.

- **GPU memory considerations**:
  - RefCOCO: ~24GB VRAM
  - RefCOCO+: ~24GB VRAM
  - RefCOCOg: ~32GB VRAM (longer expressions)
  - Adjust `CUDA_VISIBLE_DEVICES` if needed.

### Visualization

- **Visualize predictions**:
  ```bash
  bash scripts/visualize.sh
  ```
  Or use individual scripts in `vis/tools/`.

---

## Coding Style & Naming Conventions

### Python Code Style

- **Indentation**: 4 spaces (no tabs)
- **Type annotations**: Use type hints for function signatures (especially dataclasses)
- **Comments**: Bilingual (English + Chinese) for key logic; see `psalm/train/train.py` for reference
- **Docstrings**: Google-style docstrings for public functions/classes
- **Imports**: Organize as: stdlib → third-party → local (separated by blank lines)

### Naming Conventions

- **Python modules/packages**: `snake_case` (e.g., `mask_decoder`, `llava_trainer.py`)
- **Classes**: `PascalCase` (e.g., `LlavaTrainer`, `ContextCluster`)
- **Functions/variables**: `snake_case` (e.g., `build_model`, `num_epochs`)
- **Constants**: `UPPER_SNAKE_CASE` in `psalm/constants.py` (e.g., `DEFAULT_IMAGE_TOKEN`)
- **Config files**: `snake_case.yaml` (e.g., `maskformer2_swin_base_384_bs16_50ep.yaml`)
- **Scripts**: `{action}_{target}.sh` (e.g., `train_refcoco.sh`, `eval_full.sh`)
- **Logs**: `{action}_{dataset}_{timestamp}.log` (e.g., `train_refcoco_20251106_210123.log`)

### Configuration Management

- **Argparse**: Use `argparse` or `dataclasses` for script parameters (no hardcoded magic numbers)
- **YAML configs**: For model architecture (mask decoders); see `psalm/mask_config/`
- **Environment variables**: Uppercase with descriptive names (e.g., `CUDA_VISIBLE_DEVICES`, `WANDB_API_KEY`)

---

## Testing Guidelines

### Pre-commit Testing

Before submitting a PR, ensure:

1. **Smoke test**: Run `bash test/run_single_test.sh` on at least one checkpoint/dataset.
2. **Full test suite**: Run `bash test/run_all_tests.sh` for comprehensive coverage.
3. **Attach results**: Include `test/results/summary.txt` and relevant `.txt` files in PR description.

### Test Outputs

- **Logs**: `test/results/logs/{dataset}_{split}_{checkpoint}_{timestamp}.log`
- **Predictions**: `test/results/{dataset}_{split}_{checkpoint}_predictions.pkl`
- **Metrics**: `test/results/{dataset}_{split}_{checkpoint}.txt` (human-readable metrics)

### GPU Memory Management

- **RefCOCO/RefCOCO+**: 1x A100 (40GB) or 1x V100 (32GB) sufficient
- **RefCOCOg**: May require 2x GPUs or A100 (80GB) for large batches
- **Tip**: Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation

---

## Commit & Pull Request Guidelines

### Commit Messages

- **Format**: Short imperative summary (50 chars max) + optional detailed body
- **Examples**:
  - `Add RefCOCOg evaluation script`
  - `Fix memory leak in mask decoder inference`
  - `Update training loss visualization with smoothing`
- **Existing style**: Follow concise history (`backup`, `Initial commit` from early commits)

### Pull Request Checklist

Each PR must include:

1. **Motivation**: What problem does this solve? Which datasets/tasks are affected?
2. **Reproducible commands**: Exact `bash` commands to train/eval/test (with paths and flags)
3. **Key metrics**: Report accuracy/mIoU changes (before/after)
4. **Related issues**: Link to GitHub issues if applicable
5. **Visual evidence**: Screenshots of visualizations or log excerpts for qualitative claims
6. **Test results**: Attach `test/results/summary.txt` or specific `.txt` files

### Code Quality

- **Formatting**: Run `black` and `isort` on modified files (if configured)
- **Linting**: Address `flake8` or `pylint` warnings in touched code
- **Documentation**: Update `docs/` if behavior changes (especially `GETTING_STARTED.md`, `DATASET.md`)
- **Review readiness**: Only request review after local tests pass

---

## Best Practices

### When Adding New Features

1. **New model components**: Add to `psalm/model/` with proper submodule organization
2. **New tasks**: Create evaluation script in `psalm/eval/`, reference config in `psalm/mask_config/`
3. **New datasets**: Add builder script in `datasets/`, update `psalm/train/train_datasets.py`
4. **New training scripts**: Copy existing script in `scripts/`, parameterize with argparse
5. **New utilities**: Place in `tools/` if not core functionality, or `psalm/utils.py` if reusable

### File Placement Rules

- **Reusable code**: → `psalm/` (installable package)
- **Experiment scripts**: → `scripts/` (not installed)
- **Analysis tools**: → `tools/` (development utilities)
- **Documentation images**: → `assets/` (static files)
- **Training outputs**: → `logs/` (timestamped logs), `checkpoint/` (model weights)
- **Test outputs**: → `test/results/` (predictions and metrics)
- **Visualizations**: → `vis/output/` (generated images)

### Avoiding Common Pitfalls

- **DO NOT** put large binary files (checkpoints, datasets) in Git (use `.gitignore`)
- **DO NOT** hardcode paths (use argparse or environment variables)
- **DO NOT** mix data preprocessing into `psalm/` package (keep in `datasets/`)
- **DO NOT** commit IDE settings (`.idea/`, `.vscode/`) unless project-wide standards
- **DO NOT** push logs or temp files (check `.gitignore` before committing)

---

## Quick Reference

### Common Commands

```bash
# Install
pip install -e .
cd psalm/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops && sh make.sh && cd -

# Train
bash scripts/train_refcoco.sh

# Evaluate
bash scripts/eval_full.sh checkpoint/PSALM_refcoco/checkpoint-7000

# Test
bash test/run_all_tests.sh

# Visualize
python vis/tools/visualize_refcoco_results.py --checkpoint checkpoint/PSALM_refcoco/checkpoint-7000

# Analyze training loss
python tools/analysis/plot_training_loss.py --log logs/train_refcoco_20251106_210123.log
```

### Key Files to Read

- **Training entry**: `psalm/train/train.py`
- **Model builder**: `psalm/model/builder.py`
- **RefCOCO eval**: `psalm/eval/referring_segmentation.py`
- **Dataset loading**: `psalm/train/train_datasets.py`
- **Main README**: `README.md`
- **Installation guide**: `docs/INSTALL.md`

### Environment Setup

```bash
# Quick setup
bash setup_env.sh

# Full installation
bash install_psalm_env.sh

# Manual setup
pip install -e .
cd psalm/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops
sh make.sh
```

---

**Last Updated**: 2025-11-18
**Maintainer**: See `pyproject.toml` and `README.md` for contact info

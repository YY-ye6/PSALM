# Repository Guidelines

## Project Structure & Module Organization
Core Python packages are under `psalm/`, covering training loops, model builders, evaluation entry points, and mask decoder configs; keep new modules aligned with this layout (e.g., `psalm/model/...` for components, `psalm/eval/...` for task-specific runners). Shell pipelines, Deepspeed launchers, and helper utilities live in `scripts/`, while step-by-step instructions stay in `docs/`. Tests and automation scripts sit in `test/`, and checkpoints or pretrained assets belong in `checkpoint/`, `PSALM_model/`, or `PSALM_stage1/`. Dataset symlinks are expected under `datasets/`; reference JSON/YAML configs in `psalm/mask_config/` when wiring new tasks.

## Build, Test, and Development Commands
Install dependencies and expose editable modules with `pip install -e .`, then compile the MSDeformAttn CUDA ops via `cd psalm/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops && sh make.sh`. Stage-2 training is orchestrated through `bash scripts/train.sh`, which wires projector checkpoints, dataset JSONs, and Swin backbones; copy it before editing and keep environment variables (`CUDA_VISIBLE_DEVICES`, `PYTORCH_CUDA_ALLOC_CONF`) in sync. Use the evaluation scripts in `psalm/eval/` directly, e.g., `python psalm/eval/panoptic_segmentation.py --image_folder … --model_path …`, to validate on individual tasks, and prefer `bash scripts/eval_full.sh <checkpoint>` for RefCOCO-wide sweeps.

## Coding Style & Naming Conventions
All Python modules follow 4-space indentation, type-annotated dataclasses, and verbose bilingual comments as seen in `psalm/train/train.py`; match that tone when contributing to keep context for both English and Chinese readers. Keep configuration files snake_case (e.g., `maskformer2_swin_base_384_bs16_50ep.yaml`) and expose tunables via argparse or dataclass fields rather than magic numbers. Module-level constants belong in `psalm/constants.py`, and environment variables should stay uppercase with descriptive names. Use Unix-style LF line endings for generated script files instead of CRLF.

## Testing Guidelines
Smoke-test a checkpoint with `bash test/run_single_test.sh <dataset> <split> [checkpoint] [image_folder]`, which logs to `test/results/logs`. For pre-merge coverage, run `bash test/run_all_tests.sh` to iterate across RefCOCO/RefCOCO+/RefCOCOg splits; the summary `.txt` files in `test/results/` must be attached to the PR. GPU memory varies per dataset, so pin `CUDA_VISIBLE_DEVICES` before launching and keep batch sizes at script defaults unless you update the documentation.

## Commit & Pull Request Guidelines
Follow the existing concise history (`backup`, `Initial commit`) by writing short, imperative summaries plus meaningful bodies when necessary. Each PR should: (1) describe the motivation and affected datasets/checkpoints, (2) list reproducible commands (train/eval/test) and key metrics, (3) link to any related GitHub issues, and (4) include screenshots or log excerpts for visualization or accuracy claims. Run formatting/lint passes you touch, update docs when behavior changes, and request review only after tests pass locally.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DeepSmells is a research project for detecting code smells using a CNN+LSTM/BiLSTM deep learning architecture. It operates on tokenized source code (`.tok.cld` files) and classifies four code smell types: `ComplexMethod`, `ComplexConditional`, `FeatureEnvy`, `MultifacetedAbstraction`.

## Commands

### Run DeepSmells (main model)

```bash
cd program/ease_deepsmells
python main.py \
    --data "../../data/tokenizer_cs" \
    --smell "ComplexMethod" \
    --model "DeepSmells" \
    --nb_epochs 60 \
    --train_batchsize 128 \
    --valid_batchsize 128 \
    --lr 0.03 \
    --threshold 0.5 \
    --hidden_size_lstm 100 \
    --checkpoint_dir "./checkpoint" \
    --tracking_dir "./tracking/"
```

- `--model`: `"DeepSmells"` (unidirectional LSTM) or `"DeepSmells-BiLSTM"` (bidirectional)
- `--smell`: one of `ComplexMethod`, `ComplexConditional`, `FeatureEnvy`, `MultifacetedAbstraction`
- `--hidden_size_lstm`: tune per smell — smaller datasets may need smaller hidden sizes

### Run baseline autoencoders (AE-DNN, AE-CNN, AE-LSTM)

```bash
cd program/dl_models
python autoencoder.py
```

The smell list and paths are hardcoded at the bottom of `autoencoder.py`.

### Install dependencies

```bash
pip install -r requirements.txt
```

Note: `requirements.txt` pins GPU-specific wheels (CUDA 12.x for PyTorch, TF 2.15 for TensorFlow). Adjust for your environment if needed.

## Architecture

### Two independent subsystems

**`program/dl_models/`** — TensorFlow/Keras baseline (autoencoders):
- `autoencoder.py` — three autoencoder variants: AE-DNN (dense), AE-CNN, AE-LSTM; uses reconstruction error + threshold sweep to classify smells
- `inputs.py` — data loading, outlier threshold computation (z-score based), 1D/2D data retrieval from `.tok.cld` files
- `input_data.py` — `Input_data` and `Input_data2` dataclasses (plain containers)
- `configuration.py` — config dataclasses for CNN/RNN hyperparameters

**`program/ease_deepsmells/`** — PyTorch DeepSmells model:
- `main.py` — entry point; runs a full grid search over 7 `pos_weight` values × 5 `kernel_size` values (35 configs per invocation)
- `model.py` — `CNN_LSTM` and `CNN_BiLSTM`: two Conv1D layers → BatchNorm → ReLU → MaxPool → LSTM → Dense classifier; `calculate_size_lstm()` computes LSTM input size given conv/pool chain
- `train.py` — `Trainer` class with `train_one_epoch`, `valid_one_epoch`, `fit` (saves best-F1 checkpoint); evaluates Precision, Recall, F1, MCC
- `data.py` — `Dataset` wraps numpy arrays into a PyTorch `Dataset`; reshapes each sample to `(1, seq_len)` for Conv1D
- `utils.py` — `get_all_data()` calls `inputs.get_data()` from `dl_models`, then re-splits using stratified train/test split (70/30)
- `config.py` — `argument()` (argparse) and `Config` (class-level defaults)

### Data flow

```
data/tokenizer_cs/{SmellType}/{1d|2d}/{Positive|Negative}/*.tok.cld
    → inputs.get_data()          (outlier threshold, balanced sampling, padding)
    → utils.get_all_data()       (stratified 70/30 split)
    → data.Dataset               (PyTorch Dataset wrapping)
    → DataLoader → Trainer.fit() (grid search over pos_weight × kernel_size)
```

Each `.tok.cld` file contains tokenized integer sequences (one sample per line). Sequences shorter than the computed max length are zero-padded.

### Key design decisions

- **Imbalanced data**: handled via `BCEWithLogitsLoss(pos_weight=...)` — `main.py` sweeps 7 weight values to find the best setting
- **Kernel size**: swept over `[3,4,5,6,7]`; LSTM input size is derived analytically via `calculate_size_lstm()`
- **Dimension**: `Config.DIM = '1d'` is hardcoded — all current experiments use 1D tokenized inputs; 2D support exists in `inputs.py` but is not wired to `ease_deepsmells`
- **Metrics**: best checkpoint selected by validation F1; final report includes Precision, Recall, F1, MCC

## Known Issues / Local Setup

`utils.py` contains a hardcoded Colab path:
```python
sys.path.insert(0, r'/content/drive/MyDrive/LabRISE/CodeSmell/DeepSmells/program/dl_models')
```
When running locally, either update this path or run from `program/ease_deepsmells/` with `dl_models` on `PYTHONPATH`:
```bash
PYTHONPATH=../dl_models python main.py ...
```

`run.sh` also uses Colab-specific paths for `--data`, `--checkpoint_dir`, and `--tracking_dir` — update before use.

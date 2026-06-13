# program/ease_deepsmells/main.py
import os
import sys
import gc
import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np

# Add dl_models to path for inputs.find_max_individual_token and utils imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dl_models'))

import config
import utils
import data
import train
from model import SmellTransformer
from config import argument, Config

args = argument()

if __name__ == '__main__':
    SMELL = args.smell
    now = datetime.datetime.now()

    data_path = os.path.join(args.data, SMELL, Config.DIM)
    datasets = utils.get_all_data(data_path, SMELL)

    # Auto-compute pos_weight from actual label distribution (replaces manual grid search)
    neg_count = int(np.sum(datasets.train_labels == 0))
    pos_count = int(np.sum(datasets.train_labels == 1))
    pos_weight = torch.tensor(neg_count / pos_count, dtype=torch.float).to(Config.DEVICE)
    print(f'[INFO] Class balance — neg: {neg_count}, pos: {pos_count}, pos_weight: {pos_weight.item():.2f}')

    # Datasets
    train_set = data.SmellDataset(datasets.train_data, datasets.train_labels, max_seq_len=Config.MAX_SEQ_LEN)
    valid_set = data.SmellDataset(datasets.eval_data, datasets.eval_labels, max_seq_len=Config.MAX_SEQ_LEN)

    # WeightedRandomSampler — each batch sees Positive more frequently
    sample_weights = np.where(datasets.train_labels == 1, float(neg_count / pos_count), 1.0)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(train_set, batch_size=args.train_batchsize, sampler=sampler)
    valid_loader = DataLoader(valid_set, batch_size=args.valid_batchsize, shuffle=False)

    # Auto-detect vocab size (walks data directory once at startup)
    from inputs import find_max_individual_token
    print('[INFO] Computing vocab size from data...')
    vocab_size = find_max_individual_token(data_path)
    print(f'[INFO] vocab_size = {vocab_size}')

    # Model
    model = SmellTransformer(
        vocab_size=vocab_size,
        d_model=Config.D_MODEL,
        nhead=Config.NHEAD,
        num_layers=Config.N_LAYERS,
        dim_feedforward=Config.DIM_FEEDFORWARD,
        dropout=Config.DROPOUT,
        max_seq_len=Config.MAX_SEQ_LEN,
    ).to(Config.DEVICE)

    # Optimizer: AdamW
    optimizer = optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)

    # Scheduler: linear warmup → cosine decay (stepped per batch in Trainer)
    total_steps = args.nb_epochs * len(train_loader)
    warmup_steps = int(total_steps * Config.WARMUP_RATIO)
    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps))
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_steps],
    )

    # Loss
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    trainer = train.Trainer(
        device=Config.DEVICE,
        dataloader=(train_loader, valid_loader),
        model=model,
        loss_fns=(loss_fn, loss_fn),
        optimizer=optimizer,
        scheduler=scheduler,
    )

    custom_name = f'SmellTransformer_{SMELL}_{now.strftime("%d%m%Y_%H%M")}'
    best_precision, best_recall, best_f1, best_mcc = trainer.fit(
        epochs=args.nb_epochs,
        output_dir=args.checkpoint_dir,
        track_dir=args.tracking_dir,
        custom_name=custom_name,
        threshold=args.threshold,
    )

    gc.collect()

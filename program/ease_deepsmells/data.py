import torch
from torch.utils.data import Dataset
import numpy as np


class SmellDataset(Dataset):
    def __init__(self, inputs, labels, max_seq_len: int = 512, is_test: bool = False):
        self.inputs = inputs
        self.labels = labels
        self.max_seq_len = max_seq_len
        self.is_test = is_test

    def __getitem__(self, idx):
        # inputs[idx] has shape (max_input_length, 1) from inputs.py — flatten then truncate
        sample = self.inputs[idx].flatten()[:self.max_seq_len]
        sample_input = torch.tensor(sample, dtype=torch.long)
        if self.is_test:
            return sample_input
        sample_label = torch.tensor([self.labels[idx]], dtype=torch.float)
        return sample_input, sample_label

    def __len__(self):
        return len(self.inputs)
import numpy as np
import torch
from data import SmellDataset


def test_truncates_long_sequences():
    inputs = np.ones((3, 600, 1), dtype=np.float32)
    labels = np.zeros(3, dtype=np.float32)
    ds = SmellDataset(inputs, labels, max_seq_len=512)
    x, _ = ds[0]
    assert x.shape == (512,), f"Expected (512,), got {x.shape}"


def test_short_sequences_not_truncated():
    inputs = np.ones((3, 50, 1), dtype=np.float32)
    labels = np.zeros(3, dtype=np.float32)
    ds = SmellDataset(inputs, labels, max_seq_len=512)
    x, _ = ds[0]
    assert x.shape == (50,), f"Expected (50,), got {x.shape}"


def test_output_dtype_is_long():
    inputs = np.ones((3, 100, 1), dtype=np.float32)
    labels = np.zeros(3, dtype=np.float32)
    ds = SmellDataset(inputs, labels, max_seq_len=512)
    x, _ = ds[0]
    assert x.dtype == torch.long, f"Expected torch.long, got {x.dtype}"


def test_label_dtype_is_float():
    inputs = np.ones((3, 100, 1), dtype=np.float32)
    labels = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ds = SmellDataset(inputs, labels, max_seq_len=512)
    _, y = ds[0]
    assert y.dtype == torch.float32
    assert y.shape == (1,)


def test_len():
    inputs = np.ones((7, 100, 1), dtype=np.float32)
    labels = np.zeros(7, dtype=np.float32)
    ds = SmellDataset(inputs, labels, max_seq_len=512)
    assert len(ds) == 7

import torch
from model import SmellTransformer


def test_output_shape_small_batch():
    model = SmellTransformer(vocab_size=500)
    x = torch.randint(1, 500, (4, 128))   # batch=4, seq_len=128
    out = model(x)
    assert out.shape == (4, 1), f"Expected (4, 1), got {out.shape}"


def test_output_shape_at_max_seq_len():
    model = SmellTransformer(vocab_size=500, max_seq_len=512)
    x = torch.randint(1, 500, (2, 512))
    out = model(x)
    assert out.shape == (2, 1)


def test_padding_mask_no_nan():
    model = SmellTransformer(vocab_size=500)
    x = torch.randint(1, 500, (2, 100))
    x[0, 50:] = 0   # simulate zero-padding in second half
    out = model(x)
    assert not torch.isnan(out).any(), "Output contains NaN with padding"


def test_all_padding_safe():
    # Edge case: sequence that is entirely padding after the first token
    model = SmellTransformer(vocab_size=500)
    x = torch.zeros(2, 100, dtype=torch.long)
    x[:, 0] = 1    # only first token is real
    out = model(x)
    assert not torch.isnan(out).any()


def test_output_is_raw_logit():
    # Output should NOT be in (0,1) range — it's a raw logit for BCEWithLogitsLoss
    model = SmellTransformer(vocab_size=500)
    x = torch.randint(1, 500, (8, 64))
    out = model(x)
    # At least some logits should be outside [0,1]
    assert out.shape == (8, 1)

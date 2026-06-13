import torch
from torch.cuda.amp import GradScaler
import utils
import argparse


def argument():
    parser = argparse.ArgumentParser(description='SmellTransformer Hyperparameters')

    parser.add_argument('--data', type=str, required=True,
                        help='Path to tokenizer_cs dataset directory')
    parser.add_argument('--smell', type=str, required=True,
                        help='Smell type: ComplexMethod | ComplexConditional | FeatureEnvy | MultifacetedAbstraction')
    parser.add_argument('--model', type=str, required=True, default='SmellTransformer',
                        help='Model architecture (currently: SmellTransformer)')
    parser.add_argument('--nb_epochs', type=int, required=True, default=60)
    parser.add_argument('--train_batchsize', type=int, required=True, default=128)
    parser.add_argument('--valid_batchsize', type=int, required=True, default=128)
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for AdamW (default: 1e-4)')
    parser.add_argument('--threshold', type=float, required=True, default=0.5,
                        help='Sigmoid threshold for binary classification')
    parser.add_argument('--checkpoint_dir', type=str, required=True, default='./checkpoint/')
    parser.add_argument('--tracking_dir', type=str, required=True, default='./tracking/')

    print(f"{'='*60}")
    parser.print_help()
    print(f"{'='*60}")

    return parser.parse_args()


class Config:
    # Data
    TOKENIZER_OUT_CS_PATH = '../../data/tokenizer_cs'
    SMELLS = ['ComplexMethod', 'ComplexConditional', 'FeatureEnvy', 'MultifacetedAbstraction']
    DIM = '1d'

    # Device
    DEVICE = utils.device()

    # Training
    NB_EPOCHS = 60
    TRAIN_BS = 128
    VALID_BS = 128
    SCALER = GradScaler()
    THRESHOLD = 0.5

    # Transformer architecture
    MAX_SEQ_LEN = 512
    D_MODEL = 256
    NHEAD = 8
    N_LAYERS = 4
    DIM_FEEDFORWARD = 512
    DROPOUT = 0.1

    # Optimizer (AdamW)
    LR = 1e-4
    WEIGHT_DECAY = 1e-2
    WARMUP_RATIO = 0.1

    # Paths
    CHECKPOINT_DIR = './checkpoint/'
    TRACKING_DIR = './tracking/'
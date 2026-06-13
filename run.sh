python ./program/ease_deepsmells/main.py \
    --data "./data/tokenizer_cs" \
    --smell "ComplexMethod" \
    --model "SmellTransformer" \
    --nb_epochs 60 \
    --train_batchsize 128 \
    --valid_batchsize 128 \
    --threshold 0.5 \
    --checkpoint_dir "./program/ease_deepsmells/checkpoint" \
    --tracking_dir "./program/ease_deepsmells/tracking/"

# --smell: "ComplexMethod" | "ComplexConditional" | "FeatureEnvy" | "MultifacetedAbstraction"
# --model: "SmellTransformer"
# Vocab size and pos_weight are auto-detected from data at startup.
# Optimizer: AdamW (lr=1e-4), scheduler: linear warmup 10% -> cosine decay

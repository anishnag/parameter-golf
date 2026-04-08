# Parameter Golf

OpenAI's "Model Craft Challenge": train the best language model that fits in a 16MB artifact and trains in under 10 minutes on 8xH100s. Evaluated by compression on the FineWeb validation set (bits per byte, tokenizer-agnostic).

## Project Layout

```
train_gpt.py          # Main CUDA training script (torchrun). Contains model architecture,
                      #   data loading, training loop, quantization, and evaluation.
                      #   This is also the submission artifact — all code must live here.
train_gpt_mlx.py      # Apple Silicon (MLX) training script for local iteration.

data/
  cached_challenge_fineweb.py   # Downloads cached FineWeb shards from HuggingFace.
  datasets/fineweb10B_sp1024/   # Binary token shards:
      fineweb_train_*.bin       #   195 training shards (~10B tokens, uint16)
      fineweb_val_*.bin         #   1 validation shard (fixed first-50k-doc set)
  tokenizers/
      fineweb_1024_bpe.model    # SentencePiece BPE tokenizer (1024 vocab)
  manifest.json                 # Shard manifest for download verification
  tokenizer_specs.json          # Tokenizer variant configs
  download_hf_docs_and_tokenize.py  # Raw dataset export utility

records/
  track_10min_16mb/             # Leaderboard submissions (10min 8xH100 constraint)
  track_non_record_16mb/        # Non-record / unlimited-compute submissions
  # Each submission folder contains: README.md, submission.json, train log,
  #   and a self-contained train_gpt.py.

logs/                           # Local training run outputs
notebooks/                      # Exploration notebooks
requirements.txt                # Python dependencies (reference for self-setup)
```

## Key Concepts

- **Shard format**: 256-int header (magic 20240520, version 1, num_tokens) followed by uint16 token data.
- **Data loading**: `TokenStream` reads shards sequentially; `DistributedTokenLoader` partitions across ranks.
- **Validation**: `load_validation_tokens()` concatenates all val shards, truncates to seq_len-aligned length.
- **Default hyperparameters**: seq_len=1024, val_batch_size=524288, vocab_size=1024.
- **Artifact size**: code bytes + compressed model bytes must be < 16,000,000 bytes (decimal 16MB).

## Running

```bash
# Download data (use --train-shards N for smaller subset)
python3 data/cached_challenge_fineweb.py --variant sp1024

# Train on CUDA (single GPU)
RUN_ID=my_run torchrun --standalone --nproc_per_node=1 train_gpt.py

# Train on MLX (Apple Silicon, local iteration)
RUN_ID=mlx_smoke ITERATIONS=200 TRAIN_BATCH_TOKENS=8192 VAL_BATCH_SIZE=8192 VAL_LOSS_EVERY=0 python3 train_gpt_mlx.py
```

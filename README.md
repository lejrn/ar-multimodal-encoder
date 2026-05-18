# Multimodal State Encoder

Learns a joint embedding of robot camera images and proprioceptive joint
angles using NT-Xent contrastive loss (SimCLR-style). An ImageEncoder
(CNN) and PropEncoder (MLP) are trained so that the same robot state
produces nearby embeddings regardless of modality.

Training uses fully synthetic data — no dataset download needed.

## Install

```bash
uv sync
```

## Train (~1 min on CPU)

```bash
uv run python src/train.py
```

## Test

```bash
uv run pytest tests/ -v
```

# SLM-Stuff

Two from-scratch GPT implementations: a C++ GPT-2 124M stack and a PyTorch GPT-2-style training stack.

## Projects

| Project | Description | Status |
|---|---|---|
| [GPT2_in_cpp](./GPT2_in_cpp) | GPT-2 124M training and inference in C++ with a custom CPU tensor/autograd library (`tinytorch.hpp`) | In progress |
| [GPT](./GPT) | PyTorch GPT-2-style training stack (`gpt2.py`, FineWeb-Edu, HellaSwag eval, log plotting) | Trained (~1 epoch, 51.5M) |

---

## GPT2_in_cpp

A from-scratch C++ implementation of GPT-2 124M — model forward/backward, AdamW fine-tuning, and a custom CPU tensor/autograd library (`tinytorch.hpp`) — using Karpathy's `llmc` starter-pack data format.

- **Model:** GPT-2 124M loaded from `data/gpt2_124M.bin` — `max_context_length = 1024`, `vocab_size = 50257` (padded to `50304`), `num_layers = 12`, `num_heads = 12`, `hidden_size = 768`, **124,475,904 parameters** (tied word embeddings / `lm_head`).
- **Forward pass:** token + learned position embeddings → 12 pre-LN blocks (causal multi-head self-attention with `1/sqrt(head_size)` scaling + residual; LayerNorm → 4x GELU MLP + residual) → final LayerNorm → logits via the tied embedding matrix → softmax over `vocab_size` → cross-entropy loss.
- **Checkpoint format:** `llmc` `.bin` — magic `20240326`, version 3, 256-int header (`maxT, vocab, layers, heads, hidden, padded_vocab`), then float32 parameters grouped by parameter type across layers. The same format is used for pretrained GPT-2 and fine-tuned weights.

### Fine-tuning (Tiny Shakespeare)

`train_gpt2.cpp` fine-tunes pretrained GPT-2 124M on Tiny Shakespeare on CPU.

| Setting | Value |
|---|---|
| Train / val tokens | 305,260 / 32,768 (GPT-2 BPE tokenized) |
| Batch × context | `B = 4`, `T = 64` (256 tokens/step) |
| Steps | 1193 (`0..1192`, ≈ 1 epoch) |
| Optimizer | AdamW, `lr = 1e-4`, betas `(0.9, 0.95)`, `eps = 1e-8`, weight decay `0` |
| Eval | val loss every 1000 steps over 5 batches |
| Output | `data/gpt2_124M_finetuned.bin` |

Fine-tuning results:

| Result | Value |
|---|---|
| Val loss (step 0) | `[insert here]` |
| Val loss (step 1000) | `[insert here]` |
| Final train loss | `[insert here]` |
| Wall time | `[insert here]` |
| Sample generation | `[insert here]` |

### Inference

`infer_gpt2.cpp` is a standalone FP32 inference baseline (no autograd, no KV cache). `parity_gpt2.py` checks last-token logits against Hugging Face GPT-2 124M.

- **Implemented:** token + position embeddings → 12 pre-LN blocks → final LayerNorm → tied `lm_head`; token-ID prompts, greedy/temperature/top-k sampling, `--bench`, and `--dump-logits`.
- **Parity check (single prompt `15496,11,314`):** PASS — `max_abs_diff = 3.81e-4`, `cosine_similarity = 1.000000000`, argmax match (`1101`).

| Experiment | What changes | Result |
|---|---|---|
| FP32 baseline (no cache) | `B = 1`; recomputes the full prefix for every generated token | `[insert here — prefill/TTFT, decode tok/s, peak RSS]` |
| KV cache | Per-layer K/V cache; prefill + single-token decode | `[insert here — decode tok/s, speedup, KV bytes/token]` |
| Optimized kernels | Cache-blocked/transposed matmul + OpenMP, then AVX2/FMA; compare with OpenBLAS | `[insert here — GFLOP/s, % OpenBLAS ceiling, tok/s]` |
| INT8 PTQ | Per-channel INT8 weights, fused dequant-dot | `[insert here — size, tok/s, PPL delta]` |
| Q4 PTQ | Group-wise Q4 weights + scales | `[insert here — size, tok/s, PPL delta]` |
| Quality check | FP32 vs INT8/Q4 perplexity on validation data | `[insert here — dataset, PPL values]` |
| Generation demo | Prompt + sample from the fine-tuned checkpoint | `[insert here]` |

---

## GPT

PyTorch GPT-2-style training stack on FineWeb-Edu, with HellaSwag evaluation (`GPT/evals.py`) and training-log plotting (`GPT/bench.py`).

### Model and training setup

- **Model:** 51.5M-parameter GPT-2-style decoder — `n_layer = 8`, `n_head = 8`, `n_embd = 512`, `block_size = 1024`, `vocab_size = 50257` (padded to `50304`), tied embeddings, pre-LN blocks, tanh-approximation GELU, causal self-attention.
- **Data:** FineWeb-Edu 10B-token subset (`GPT/edu_fineweb10B/`), GPT-2 BPE tokenized. Validation uses 20 × 128 × 1024 = 2,621,440 tokens.
- **Hardware:** single RTX 4050 Laptop 6GB, PyTorch with `torch.compile`, TF32, and bfloat16 autocast.

| Setting | Value |
|---|---|
| Batch × context | `B = 4`, `T = 1024` |
| Effective batch | `524,288` tokens/step (`grad_accum_steps = 128`) |
| Steps | `18,000` (~0.94 epoch) |
| LR schedule | AdamW, max `6e-4`, linear warmup `715` steps, cosine decay; reached `lr ≈ 3.6e-4` at step `18,000` |
| Validation | `val_B = 4`, `val_loss_steps = 640` (2,621,440 tokens) |
| Checkpoints | every 2,000 steps; `model_18000.pt` saved with matching `val_loss = 3.3891` |
| Eval | val loss and HellaSwag every 250 steps |

### Results

Training ran to step `18,000` (~0.94 epoch), saving `GPT/log/model_18000.pt` at `lr ≈ 3.6e-4`.

| Result | Value |
|---|---|
| Final validation loss | `3.3891` (step `18,000`, `model_18000.pt`) |
| Final HellaSwag accuracy | `0.2712` (`2712/10042`; best `0.2755` at step `17,500`, within eval noise) |
| Best validation loss | `3.3891` (step `18,000`) |
| Training curve | `GPT/bench.png` (regenerated by `GPT/bench.py`) |
| Sample generations | Not generated during training |

![GPT training progress vs OpenAI GPT-2/GPT-3](GPT/bench.png)

`GPT/bench.py` parses `GPT/log/log.txt` and plots train/val loss, HellaSwag accuracy, and parameter count vs HellaSwag against GPT-2/GPT-3 baselines and Karpathy 124M markers.

### Planned ablations

Controlled PyTorch architecture study on a fixed token budget, seed, and data slice — one variable at a time, evaluated with FineWeb-Edu validation loss/PPL.

| Variant | Change | Result |
|---|---|---|
| Baseline | 8L/8H/512, learned positions, GELU, tied embeddings | `[insert here]` |
| + RMSNorm | Replace LayerNorm with RMSNorm | `[insert here]` |
| + SwiGLU | Parameter-matched SwiGLU FFN | `[insert here]` |
| + RoPE | Rotary position embeddings | `[insert here]` |
| + Untied embeddings | Separate `wte` and `lm_head` | `[insert here]` |

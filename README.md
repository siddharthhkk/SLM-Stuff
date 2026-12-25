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
| Val loss (step 0) | `5.32541` |
| Val loss (step 1000) | `3.89343` |
| Final train loss | `2.93336` (step 1192; last-100 mean `~3.58`) |
| Wall time | `5h 18m 59s` (`~16.0s/step`) |
| Sample generation | See below |

`ROMEO:\n` from `data/gpt2_124M_finetuned.bin` (`--temperature 0.8 --top-k 50 --seed 1337`, 64 tokens):

```text
This is your sister.

<|endoftext|>ROMEO:
You have been in love with her, she hath had,
But she hath not: 'tis now a cold-cold kiss
To sweet my heart.

<|endoftext|>ELBOW:
And so am I in love with my sister:
Come, I
```

### Inference

`infer_gpt2.cpp` is a standalone C++ GPT-2 124M inference implementation (no autograd), with FP32 no-cache baseline (`--no-cache`), KV-cached decode, AVX2/FMA kernels (`--kernel fast`), INT8/Q4 quantization (`--quant`), and perplexity evaluation (`--ppl-file`). It defaults to the fine-tuned checkpoint `data/gpt2_124M_finetuned.bin`; pass `--ckpt data/gpt2_124M.bin` to use the pretrained base weights. `parity_gpt2.py` checks last-token logits against Hugging Face GPT-2 124M using the base checkpoint.

- **Implemented:** token + position embeddings → 12 pre-LN blocks → final LayerNorm → tied `lm_head`; token-ID prompts, greedy/temperature/top-k sampling; FP32 no-cache and per-layer K/V cache; AVX2/FMA + OpenMP linear kernels; per-channel INT8 and group-wise Q4 PTQ; PPL mode; `--bench`, and `--dump-logits`.
- **Parity check (single prompt `15496,11,314`):** PASS — `max_abs_diff = 7.63e-5`, `mean_abs_diff = 1.77e-5`, `cosine_similarity = 1.000000000`, argmax match (`1101`).

| Experiment | What changes | Result |
|---|---|---|
| FP32 baseline (no cache) | `B = 1`; recomputes full prefix per token | `prefill 324.2 ms`, `TTFT 324.2 ms`, `decode 2.56 tok/s`, `peak RSS 483 MiB` |
| KV cache | Per-layer K/V cache; prefill + single-token decode (scalar matmul) | `decode 48.28 tok/s` (`18.9x` baseline); `73,728 B/token` (`72 MiB` at 1024 ctx); `peak RSS 555 MiB` |
| Optimized kernels | AVX2/FMA microkernels + OpenMP; compare with PyTorch/MKL ceiling | `decode 55.77 tok/s` (`21.8x` baseline); `prefill 50.1 ms` (`6.5x`); `~158 GFLOP/s` prefill (`66%` of MKL), `~13.8 GFLOP/s` decode (`87%` of MKL) |
| INT8 PTQ | Per-channel symmetric INT8 weights, fused dequant-dot | `127.7 MB` (`3.9x` smaller), `peak RSS 202 MiB`, `166.9 tok/s` (`65.2x` baseline); PPL `+0.18%` |
| Q4 PTQ | Group-32 symmetric Q4 linear weights + scales; tied embedding/`lm_head` kept INT8 | `95.5 MB` (`5.2x` smaller), `peak RSS 171 MiB`, `185.3 tok/s` (`72.4x` baseline); PPL `+4.66%` |
| Quality check | FP32 vs INT8/Q4 PPL; `ctx = 512`; fine-tuned checkpoint | Tiny Shakespeare val (32,256 tok / 63 windows): FP32 `38.00`, INT8 `38.07` (`+0.18%`), Q4 `39.77` (`+4.66%`); mean NLL `3.6376 / 3.6393 / 3.6831` |
| Generation demo | Prompt + sample from fine-tuned checkpoint | See `ROMEO:\n` sample in fine-tuning section above |

**Benchmark protocol:** All benchmark, PTQ, PPL, and generation rows use the fine-tuned checkpoint `data/gpt2_124M_finetuned.bin` (the binary default). The parity check is the only result using the pretrained base `data/gpt2_124M.bin` (to compare against HF GPT-2). `OMP_NUM_THREADS=8`, 32-token Tiny Shakespeare validation prompt, 16 generated tokens, greedy decoding, median of 5 runs. Decode tok/s covers the 15 decode tokens (excludes prefill). Peak RSS includes the allocated KV cache (`72 MiB` for 1024 context). Effective GFLOP/s uses linear-layer FLOPs (`247.1 MFLOP/token`); MKL ceiling was measured on identical linear shapes with distinct per-layer weights. Thread sweep (FP32 fast, 1/2/4/8 threads): prefill `177.0 / 109.1 / 82.7 / 50.7 ms`, decode `38.6 / 51.0 / 52.6 / 50.9 tok/s` (decode is memory-bandwidth-bound around 2–4 threads). Naive Q4 on the tied embedding/`lm_head` collapsed base-model FineWeb PPL to `523.7` vs `26.14`, so Q4 keeps that table at INT8.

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

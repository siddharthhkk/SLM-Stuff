#!/usr/bin/env python3
"""Compare infer_gpt2.cpp last-token logits against Hugging Face GPT-2.

Usage:
  python3 parity_gpt2.py --tokens 15496,11,314
  python3 parity_gpt2.py --tokens 15496,11,314 --binary ./infer_gpt2
  python3 parity_gpt2.py --tokens 15496,11,314 --logits /tmp/ref.bin
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import GPT2LMHeadModel


def parse_tokens(s: str):
    return [int(x) for x in s.replace(",", " ").split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="15496,11,314",
                    help="comma/whitespace-separated prompt token IDs")
    ap.add_argument("--model", default="gpt2", help="HF model name/path")
    ap.add_argument("--binary", default="./infer_gpt2",
                    help="infer_gpt2 binary to invoke when --logits is not given")
    ap.add_argument("--ckpt", default="data/gpt2_124M.bin")
    ap.add_argument("--logits", default=None,
                    help="existing raw FP32 logits dump (skips running binary)")
    args = ap.parse_args()

    tokens = parse_tokens(args.tokens)
    if not tokens:
        raise SystemExit("empty token list")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = GPT2LMHeadModel.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        ids = torch.tensor([tokens], dtype=torch.long)
        ref_logits = model(input_ids=ids).logits[0, -1].cpu().numpy()

    tmp_path = None
    logits_path = args.logits
    if logits_path is None:
        fd, tmp_path = tempfile.mkstemp(suffix=".bin", prefix="gpt2_logits_")
        os.close(fd)
        logits_path = tmp_path
        cmd = [
            args.binary,
            "--ckpt", args.ckpt,
            "--tokens", ",".join(map(str, tokens)),
            "--max-new-tokens", "0",
            "--dump-logits", logits_path,
        ]
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        subprocess.run(cmd, check=True, env=env)

    try:
        raw = np.fromfile(logits_path, dtype=np.float32)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    vocab = ref_logits.shape[0]
    if raw.size < vocab:
        raise SystemExit(
            f"logits dump has {raw.size} floats, need at least {vocab} for GPT-2 vocab"
        )
    got = raw[:vocab]

    diff = np.abs(got - ref_logits)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    denom = float(np.linalg.norm(got) * np.linalg.norm(ref_logits))
    cosine = float(np.dot(got, ref_logits) / denom) if denom > 0 else float("nan")
    got_argmax = int(np.argmax(got))
    ref_argmax = int(np.argmax(ref_logits))
    print(f"prompt_tokens: {len(tokens)}")
    print(f"logits_dump_floats: {raw.size} (compared first {vocab})")
    print(f"max_abs_diff: {max_abs:.6e}")
    print(f"mean_abs_diff: {mean_abs:.6e}")
    print(f"cosine_similarity: {cosine:.9f}")
    print(f"argmax: got={got_argmax} ref={ref_argmax} match={got_argmax == ref_argmax}")
    print(f"ref_logit_range: [{ref_logits.min():.4f}, {ref_logits.max():.4f}]")
    print(f"got_logit_range: [{got.min():.4f}, {got.max():.4f}]")

    ok = max_abs < 1e-3 and cosine > 0.999999
    print(f"parity: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

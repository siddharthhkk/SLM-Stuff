"""Untied embeddings ablation runner for GPT."""

import json
import math
import os
import time

import torch

from gpt2 import GPTconfig, GPT, DataLoader


VARIANT = 'untied'
STEPS = 1000
SEED = 1337
MAX_LR = 6e-4
MIN_LR = MAX_LR * 0.1
TOTAL_BATCH_SIZE = 524288
B = 4
T = 1024
VAL_TOKENS = 20 * 128 * 1024
VAL_EVERY = 250
VAL_STEPS = VAL_TOKENS // (B * T)
WARMUP_STEPS = max(1, round(STEPS * 715 / 38146))


def lr_scheduler(it):
    if it < WARMUP_STEPS:
        return MAX_LR * (it + 1) / WARMUP_STEPS
    if it > STEPS:
        return MIN_LR
    decay_ratio = (it - WARMUP_STEPS) / (STEPS - WARMUP_STEPS)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)


def evaluate_val_loss(raw_model, val_loader, device, device_type):
    raw_model.eval()
    val_loader.reset()
    loss_acc = 0.0
    with torch.no_grad():
        for _ in range(VAL_STEPS):
            x, y = val_loader.next_batch()
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, loss = raw_model(x, y)
            loss = loss / VAL_STEPS
            loss_acc += loss.detach()
    return loss_acc.item()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, 'ablations')
    os.makedirs(out_dir, exist_ok=True)
    log_file = os.path.join(out_dir, 'log.txt')
    summary_file = os.path.join(out_dir, 'summary.json')

    torch.set_float32_matmul_precision('high')
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device_type = 'cuda' if device.startswith('cuda') else 'cpu'

    assert TOTAL_BATCH_SIZE % (B * T) == 0
    grad_accum_steps = TOTAL_BATCH_SIZE // (B * T)
    assert VAL_TOKENS % (B * T) == 0

    train_loader = DataLoader(B=B, T=T, process_rank=0, num_processes=1, split='train', verbose=True)
    val_loader = DataLoader(B=B, T=T, process_rank=0, num_processes=1, split='val', verbose=True)

    raw_model = GPT(GPTconfig(vocab_size=50304)).to(device)
    num_params = sum(p.numel() for p in raw_model.parameters())
    print(f'variant: {VARIANT}')
    print(f'parameters: {num_params:,}')
    print(f'steps: {STEPS}, seed: {SEED}, warmup_steps: {WARMUP_STEPS}')
    print(f'device: {device}, out_dir: {out_dir}')

    model = torch.compile(raw_model)
    optim = raw_model.configure_optimizers(
        lr=MAX_LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
        device_type=device_type)

    val_history = []
    wall_start = time.time()
    with open(log_file, 'a') as log:
        log.write(f'=== variant={VARIANT} steps={STEPS} seed={SEED} ===\n')
        for step in range(STEPS):
            t0 = time.time()

            if step % VAL_EVERY == 0:
                val_loss = evaluate_val_loss(
                    raw_model, val_loader, device, device_type)
                val_history.append((step, val_loss))
                print(f'validation loss: {val_loss:.4f}')
                log.write(f'{step} val {val_loss:.4f}\n')
                log.flush()

            model.train()
            optim.zero_grad()
            loss_accum = 0.0
            for micro_step in range(grad_accum_steps):
                x, y = train_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(x, y)
                loss = loss / grad_accum_steps
                loss_accum += loss.detach()
                loss.backward()

            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = lr_scheduler(step)
            for param_group in optim.param_groups:
                param_group['lr'] = lr
            optim.step()
            if device_type == 'cuda':
                torch.cuda.synchronize()

            t1 = time.time()
            dt = (t1 - t0) * 1000
            tok_sec = (B * T * grad_accum_steps) / (t1 - t0)
            print(
                f'loss at {step} is {loss_accum.item()}, lr: {lr:.4e}, '
                f'norm: {norm:.4f}, dt: {dt:.2f}ms, tok/sec: {tok_sec:.2f}')
            log.write(f'{step} train {loss_accum.item():.6f}\n')
            log.flush()

        final_val_loss = evaluate_val_loss(
            raw_model, val_loader, device, device_type)
        val_history.append((STEPS, final_val_loss))
        print(f'final validation loss: {final_val_loss:.4f}')
        log.write(f'{STEPS} val {final_val_loss:.4f}\n')
        log.flush()

    elapsed = time.time() - wall_start
    best_val = min(v for _, v in val_history)
    summary = {
        'variant': VARIANT,
        'seed': SEED,
        'steps': STEPS,
        'tokens_per_step': TOTAL_BATCH_SIZE,
        'total_tokens': STEPS * TOTAL_BATCH_SIZE,
        'parameters': num_params,
        'warmup_steps': WARMUP_STEPS,
        'val_every': VAL_EVERY,
        'val_steps': VAL_STEPS,
        'final_val_loss': final_val_loss,
        'final_ppl': math.exp(final_val_loss),
        'best_val_loss': best_val,
        'val_history': val_history,
        'elapsed_s': elapsed,
        'tok_per_s': STEPS * TOTAL_BATCH_SIZE / elapsed,
    }
    all_results = {}
    if os.path.exists(summary_file):
        with open(summary_file) as f:
            all_results = json.load(f)
    all_results[VARIANT] = summary
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'wrote {summary_file}')


if __name__ == '__main__':
    main()

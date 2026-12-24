"""Parse the GPT training log and plot loss, HellaSwag, and params-vs-HellaSwag."""
# python bench.py --log log/log.txt --out bench.png --params-m 51.5

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG = os.path.join(BASE_DIR, "log", "log.txt")
DEFAULT_OUT = os.path.join(BASE_DIR, "bench.png")

STEPS_PER_EPOCH = 19073  # 19073 steps * 524288 tokens ~= 10B tokens

# Baselines from play.ipynb
LOSS_BASELINE = {"124M": 3.2924}  # GPT-2 124M FineWeb-Edu val loss
HELLA2_BASELINE = {  # HellaSwag acc_norm for GPT-2
    "124M": 0.294463,
    "350M": 0.375224,
    "774M": 0.431986,
    "1558M": 0.488946,
}
HELLA3_BASELINE = {  # HellaSwag acc_norm for GPT-3
    "124M": 0.337,
    "350M": 0.436,
    "774M": 0.510,
    "1558M": 0.547,
}
PARAMS_M = {  # parameter counts (millions) for the labels above
    "124M": 124.4,
    "350M": 354.8,
    "774M": 774.0,
    "1558M": 1558.0,
}

# Karpathy's reported/approx 124M results (build-nanogpt video).
KARPATHY_MARKERS = [
    {"label": "1ep (10B tok)", "step": STEPS_PER_EPOCH, "val_loss": 3.06, "hella": 0.30},
    {"label": "4ep (40B tok)", "step": 4 * STEPS_PER_EPOCH, "val_loss": 2.85, "hella": 0.33},
]


def parse_log(path):
    streams = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            try:
                step, val = int(parts[0]), float(parts[2])
            except ValueError:
                continue
            streams.setdefault(parts[1], {})[step] = val
    return {k: list(zip(*sorted(v.items()))) for k, v in streams.items() if v}


def find_log(path):
    if path:
        if not os.path.exists(path):
            raise SystemExit(f"log file not found: {path}")
        return path
    for candidate in (DEFAULT_LOG, os.path.join(os.getcwd(), "log", "log.txt")):
        if os.path.exists(candidate):
            return candidate
    raise SystemExit(f"no log found at {DEFAULT_LOG} (pass --log)")


def _nearest(xs, ys, target):
    idx = min(range(len(xs)), key=lambda i: abs(xs[i] - target))
    return xs[idx], ys[idx]


def plot_log(streams, size, out_path, params_m=51.5):
    loss_baseline = LOSS_BASELINE.get(size)
    hella2 = HELLA2_BASELINE.get(size)
    hella3 = HELLA3_BASELINE.get(size)
    model_label = f"ours ({params_m:g}M)"

    max_step = max(xs[-1] for xs, _ in streams.values())
    xmax = max(max_step, STEPS_PER_EPOCH) * 1.05
    markers = [m for m in KARPATHY_MARKERS if m["step"] <= xmax]
    epoch_lines = [e * STEPS_PER_EPOCH for e in range(1, int(xmax // STEPS_PER_EPOCH) + 1)]

    fig, (ax_loss, ax_hella, ax_params) = plt.subplots(1, 3, figsize=(22, 6))

    # Panel 1: train/val loss
    if "train" in streams:
        xs, ys = streams["train"]
        ax_loss.plot(xs, ys, label=f"{model_label} train loss", alpha=0.6, lw=1.0)
        print("Min Train Loss:", min(ys))
    if "val" in streams:
        xs, ys = streams["val"]
        ax_loss.plot(xs, ys, label=f"{model_label} val loss", lw=1.5)
        print("Min Validation Loss:", min(ys))
    if loss_baseline is not None:
        ax_loss.axhline(loss_baseline, color="r", linestyle="--",
                        label=f"OpenAI GPT-2 ({size}) val loss")
    if markers:
        ax_loss.scatter([m["step"] for m in markers], [m["val_loss"] for m in markers],
                        marker="*", s=160, color="r", zorder=5,
                        label="Karpathy 124M (reported/approx)")
        for m in markers:
            ax_loss.annotate(m["label"], (m["step"], m["val_loss"]),
                             textcoords="offset points", xytext=(4, 6), fontsize=8, color="r")
    for e_step in epoch_lines:
        ax_loss.axvline(e_step, color="gray", linestyle=":", lw=0.7, alpha=0.5)
    loss_vals = []
    for k in ("train", "val"):
        if k in streams:
            loss_vals.extend(streams[k][1])
    if loss_baseline is not None:
        loss_vals.append(loss_baseline)
    loss_vals += [m["val_loss"] for m in markers]
    ax_loss.set_yscale("log")
    ax_loss.set_ylim(top=max(4.0, max(loss_vals or [1.0]) * 1.05))
    ax_loss.set_xlim(0, xmax)
    ax_loss.set_xlabel("steps")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.2)

    # Panel 2: HellaSwag acc_norm
    if "hella" in streams:
        xs, ys = streams["hella"]
        ax_hella.plot(xs, ys, label=model_label, lw=1.5)
        print("Max Hellaswag eval:", max(ys))
    if hella2 is not None:
        ax_hella.axhline(hella2, color="r", linestyle="--",
                         label=f"OpenAI GPT-2 ({size}) checkpoint")
    if hella3 is not None:
        ax_hella.axhline(hella3, color="g", linestyle="--",
                         label=f"OpenAI GPT-3 ({size}) checkpoint")
    if markers:
        ax_hella.scatter([m["step"] for m in markers], [m["hella"] for m in markers],
                         marker="*", s=160, color="r", zorder=5,
                         label="Karpathy 124M (reported/approx)")
        for m in markers:
            ax_hella.annotate(m["label"], (m["step"], m["hella"]),
                              textcoords="offset points", xytext=(4, 6), fontsize=8, color="r")
    for e_step in epoch_lines:
        ax_hella.axvline(e_step, color="gray", linestyle=":", lw=0.7, alpha=0.5)
    hella_vals = list(streams["hella"][1]) if "hella" in streams else []
    hella_vals += [v for v in (hella2, hella3) if v is not None]
    hella_vals += [m["hella"] for m in markers]
    ax_hella.set_xlim(0, xmax)
    ax_hella.set_ylim(max(0.0, min(hella_vals) - 0.02), max(hella_vals) + 0.02)
    ax_hella.set_xlabel("steps")
    ax_hella.set_ylabel("accuracy")
    ax_hella.set_title("HellaSwag eval")
    ax_hella.legend()
    ax_hella.grid(alpha=0.2)

    # Panel 3: params vs HellaSwag (bigger-model scaling + our checkpoints)
    labels = list(PARAMS_M.keys())
    x2 = [PARAMS_M[k] for k in labels]
    y2 = [HELLA2_BASELINE[k] for k in labels]
    y3 = [HELLA3_BASELINE[k] for k in labels]
    ax_params.plot(x2, y2, "o--", color="r", label="OpenAI GPT-2")
    ax_params.plot(x2, y3, "s--", color="g", label="OpenAI GPT-3")
    for k, x, y in zip(labels, x2, y2):
        ax_params.annotate(k, (x, y), textcoords="offset points",
                           xytext=(4, -12), fontsize=7, color="r")
    for k, x, y in zip(labels, x2, y3):
        ax_params.annotate(k, (x, y), textcoords="offset points",
                           xytext=(4, 6), fontsize=7, color="g")
    ax_params.scatter([PARAMS_M["124M"]] * len(KARPATHY_MARKERS),
                      [m["hella"] for m in KARPATHY_MARKERS],
                      marker="*", s=160, color="r", zorder=6,
                      label="Karpathy 124M (reported/approx)")
    for m in KARPATHY_MARKERS:
        ax_params.annotate("1ep" if "1ep" in m["label"] else "4ep",
                           (PARAMS_M["124M"], m["hella"]),
                           textcoords="offset points", xytext=(5, 5), fontsize=7, color="r")

    ours = []
    if "hella" in streams:
        xs, ys = streams["hella"]
        max_ep = int(round(xs[-1] / STEPS_PER_EPOCH))
        if max_ep == 0:
            ours.append((xs[-1], ys[-1], model_label))
        else:
            for e in range(1, max_ep + 1):
                target = e * STEPS_PER_EPOCH
                step, val = _nearest(xs, ys, target)
                if abs(step - target) <= STEPS_PER_EPOCH // 2:
                    ours.append((step, val, f"{model_label} {e}ep"))
    for _, val, label in ours:
        ax_params.scatter([params_m], [val], color="tab:blue", s=70, zorder=7,
                          edgecolor="white")
        ax_params.annotate(label, (params_m, val), textcoords="offset points",
                           xytext=(5, 5), fontsize=8, color="tab:blue")

    yvals3 = y2 + y3 + [m["hella"] for m in KARPATHY_MARKERS] + [v for _, v, _ in ours]
    ax_params.set_xscale("log")
    ax_params.set_xlim(min(min(x2), params_m) * 0.8, max(x2) * 1.25)
    ax_params.set_ylim(max(0.0, min(yvals3) - 0.02), max(yvals3) + 0.02)
    ax_params.set_xlabel("parameters (M)")
    ax_params.set_ylabel("HellaSwag acc_norm")
    ax_params.set_title("Params vs HellaSwag")
    ax_params.grid(alpha=0.2, which="both")
    ax_params.legend(fontsize=7.5, loc="lower right")

    fig.suptitle(f"GPT ({params_m:g}M) training progress vs OpenAI GPT-2/GPT-3", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", default=None, help="path to training log.txt")
    p.add_argument("--size", default="124M", choices=sorted(LOSS_BASELINE.keys() | HELLA2_BASELINE.keys()),
                   help="reference GPT-2/GPT-3 baseline size")
    p.add_argument("--params-m", type=float, default=51.5, help="our model parameter count in millions")
    p.add_argument("--out", default=DEFAULT_OUT, help="output plot path")
    args = p.parse_args()

    log_path = find_log(args.log)
    print(f"Reading {log_path}")
    streams = parse_log(log_path)
    if not streams:
        raise SystemExit(f"no train/val/hella lines found in {log_path}")
    print("Reference HellaSwag acc_norm:")
    for k in PARAMS_M:
        print(f"  {k}: GPT-2 {HELLA2_BASELINE[k]:.4f}, GPT-3 {HELLA3_BASELINE[k]:.4f}")
    plot_log(streams, args.size, args.out, args.params_m)


if __name__ == "__main__":
    main()

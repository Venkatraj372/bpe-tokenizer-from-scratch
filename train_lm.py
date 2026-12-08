"""Does the tokenizer change how well the Day 12 mini GPT learns?

Trains the same GPT (4 layers, 4 heads, 128-dim, 128-token context, same steps) on Shakespeare with:
  - characters (65 tokens), as on Day 12
  - BPE with 512 tokens
  - BPE with 2048 tokens

Losses per token are not comparable across tokenizers (a BPE token carries more text), so every model is
scored in **bits per character** on the same validation text:
    bits/char = (loss per token / ln 2) x (tokens / characters)

    python train_lm.py            # ~5 min on an RTX 3050, much longer on CPU
    python train_lm.py --quick    # smoke test
Outputs: results_lm.json, plots/lm_bits_per_char.png, samples_lm.md
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from bpe import BPETokenizer
from experiments import load_shakespeare
from model import GPT, GPTConfig

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CharTok:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def batch(data, block, bs, g):
    ix = torch.randint(len(data) - block - 1, (bs,), generator=g)
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def val_loss(model, data, block, n_batches=40):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    losses = [model(*batch(data, block, 32, g))[1].item() for _ in range(n_batches)]
    model.train()
    return sum(losses) / len(losses)


def run(name, tok, train_text, val_text, steps, block=128, bs=16, lr=2e-3):
    torch.manual_seed(0)
    tr = torch.tensor(tok.encode(train_text), dtype=torch.long)
    va = torch.tensor(tok.encode(val_text), dtype=torch.long)
    tokens_per_char = len(va) / len(val_text)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block, n_layer=4, n_head=4, n_embd=128, dropout=0.1)
    model = GPT(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    history, t0 = [], time.time()
    for step in range(steps + 1):
        if step % max(1, steps // 10) == 0 or step == steps:
            vl = val_loss(model, va, block)
            history.append({"step": step, "val_loss_per_token": vl,
                            "val_bits_per_char": vl / math.log(2) * tokens_per_char})
            print(f"[{name}] step {step:5d} | loss/token {vl:.3f} | bits/char {history[-1]['val_bits_per_char']:.3f}"
                  f" | {time.time() - t0:5.0f}s", flush=True)
        if step == steps:
            break
        warm = 100
        lr_now = lr * (step + 1) / warm if step < warm else \
            lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        _, loss = model(*batch(tr, block, bs, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    gen = torch.Generator(device=DEVICE).manual_seed(11)
    prompt = torch.tensor([tok.encode("ROMEO:\n")], device=DEVICE)
    sample = tok.decode(model.generate(prompt, 150, temperature=0.8, generator=gen)[0].tolist())
    last = history[-1]
    return {"vocab_size": tok.vocab_size, "params": model.num_params(),
            "embedding_params": tok.vocab_size * cfg.n_embd,
            "train_tokens": len(tr), "tokens_per_char": round(tokens_per_char, 4),
            "context_chars": round(block / tokens_per_char), "steps": steps,
            "val_loss_per_token": round(last["val_loss_per_token"], 4),
            "val_bits_per_char": round(last["val_bits_per_char"], 4),
            "train_time_s": round(time.time() - t0, 1), "history": history, "sample": sample}


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"characters": "#9ca3af", "bpe_512": "#60a5fa", "bpe_2048": "#2563eb"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in results.items():
        h = r["history"]
        ax.plot([p["step"] for p in h[1:]], [p["val_bits_per_char"] for p in h[1:]], lw=2,
                color=colors.get(name), label=f"{name} (vocab {r['vocab_size']}, sees ~{r['context_chars']} chars)")
    ax.set_xlabel("training step (same model, same steps)")
    ax.set_ylabel("validation bits per character (lower = better)")
    ax.set_title("Same mini GPT, three tokenizers")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    (ROOT / "plots").mkdir(exist_ok=True)
    fig.savefig(ROOT / "plots" / "lm_bits_per_char.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = 40 if args.quick else args.steps
    train_text, val_text = load_shakespeare()
    print(f"device={DEVICE}")

    toks = {"characters": CharTok(train_text)}
    for v in (512, 2048):
        print(f"training BPE {v} ...")
        toks[f"bpe_{v}"] = BPETokenizer().train(train_text, v)

    results = {name: run(name, tok, train_text, val_text, steps) for name, tok in toks.items()}
    out = "results_lm_quick.json" if args.quick else "results_lm.json"
    (ROOT / out).write_text(json.dumps(results, indent=2))
    lines = ["# Mini GPT samples by tokenizer (prompt `ROMEO:`, temperature 0.8)", ""]
    for name, r in results.items():
        lines += [f"## {name} (vocab {r['vocab_size']}): {r['val_bits_per_char']} bits/char", "", "```",
                  r["sample"], "```", ""]
    (ROOT / ("samples_lm_quick.md" if args.quick else "samples_lm.md")).write_text("\n".join(lines))
    if not args.quick:
        plot(results)
    print("\n".join(f"{k:12s} {v['val_bits_per_char']:.3f} bits/char  (context ~{v['context_chars']} chars)"
                    for k, v in results.items()))


if __name__ == "__main__":
    main()

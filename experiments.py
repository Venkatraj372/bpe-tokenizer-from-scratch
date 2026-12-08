"""Tokenizer experiments (CPU, about 1-2 minutes):

  1. Characters vs words vs BPE: vocabulary size, compression, unknown words
  2. BPE vocabulary size vs compression (256 -> 8192)
  3. Tamil vs English: what the same meaning costs in tokens (my BPE + OpenAI's tokenizers if tiktoken can load them)
  4. Why the pre-tokenization regex matters for Tamil

    python experiments.py
Outputs: results_tokenizer.json, plots/compression_vs_vocab.png, plots/tamil_vs_english.png, tokenizers/*.json
"""
import json
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import regex as re

from bpe import GPT2_PATTERN, MARKS_PATTERN, BPETokenizer

ROOT = Path(__file__).parent
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
TOKDIR = ROOT / "tokenizers"
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
KURAL_URL = "https://raw.githubusercontent.com/tk120404/thirukkural/master/thirukkural.json"
BLUE, GREY, ORANGE = "#2563eb", "#9ca3af", "#ea580c"


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def load_shakespeare():
    text = download(SHAKESPEARE_URL, DATA / "input.txt").read_text(encoding="utf-8")
    n = int(len(text) * 0.9)
    return text[:n], text[n:]


def load_kural():
    """Thirukkural: 1,330 couplets, each with a modern Tamil explanation (mv) and an English explanation.
    The two explanations carry the same meaning, so they make a fair 'same content, two languages' test."""
    d = json.loads(download(KURAL_URL, DATA / "thirukkural.json").read_text(encoding="utf-8"))["kural"]
    tamil = [k["mv"].strip() for k in d]
    english = [k["explanation"].strip() for k in d]
    couplets = [k["Line1"] + "\n" + k["Line2"] for k in d]
    return tamil, english, couplets


def load_tiktoken():
    """OpenAI's real tokenizers. Needs `pip install tiktoken` and internet the first time; skipped if unavailable."""
    encs = {}
    try:
        import tiktoken
    except ImportError:
        print("tiktoken not installed: skipping OpenAI tokenizers")
        return encs
    for name, label in (("gpt2", "GPT-2 (50k)"), ("cl100k_base", "GPT-4 (100k)"), ("o200k_base", "GPT-4o (200k)")):
        try:
            encs[label] = tiktoken.get_encoding(name)
        except Exception as e:  # noqa: BLE001 (network blocked, etc.)
            print(f"could not load {name}: {type(e).__name__}")
    return encs


# ---------------------------------------------------------------- 1. chars vs words vs BPE
def granularity(train, val):
    words_re = re.compile(r"\w+|[^\w\s]")
    tr_words, va_words = words_re.findall(train), words_re.findall(val)
    word_vocab = set(tr_words)
    oov = sum(w not in word_vocab for w in va_words) / len(va_words)
    oov_types = sorted({w for w in va_words if w not in word_vocab})
    tok = BPETokenizer().train(train, 2048)
    ids = tok.encode(val)
    return {
        "characters": {"vocab_size": len(set(train)), "chars_per_token": 1.0, "unknown_rate": 0.0},
        "words": {"vocab_size": len(word_vocab), "chars_per_token": round(len(val) / len(va_words), 2),
                  "unknown_rate": round(oov, 4), "unknown_examples": oov_types[:12]},
        "bpe_2048": {"vocab_size": 2048, "chars_per_token": round(len(val) / len(ids), 2), "unknown_rate": 0.0},
    }


# ---------------------------------------------------------------- 2. vocab size vs compression
def vocab_sweep(train, val, sizes=(256, 512, 1024, 2048, 4096, 8192)):
    rows, final = [], None
    for v in sizes:
        t0 = time.time()
        tok = BPETokenizer().train(train, v)
        secs = time.time() - t0
        ids = tok.encode(val)
        assert tok.decode(ids) == val, "round trip failed"
        rows.append({"vocab_size": v, "val_tokens": len(ids), "chars_per_token": round(len(val) / len(ids), 3),
                     "train_time_s": round(secs, 2)})
        print(f"  vocab {v:5d}: {len(val) / len(ids):.2f} chars/token, trained in {secs:.1f}s")
        TOKDIR.mkdir(exist_ok=True)
        tok.save(TOKDIR / f"shakespeare_{v}.json")
        final = tok
    first = [final.vocab[i].decode("utf-8", "replace") for i in range(256, 276)]
    longest = sorted((final.vocab[i] for i in range(256, final.vocab_size)), key=len, reverse=True)[:15]
    example = "ROMEO: What light through yonder window breaks?"
    return rows, {"first_20_merges": first,
                  "longest_tokens": [b.decode("utf-8", "replace") for b in longest],
                  "example": final.token_strings(final.encode(example))}


# ---------------------------------------------------------------- 3. Tamil vs English
def language_cost(tamil, english, couplets, shakespeare_train, tiktoken_encs):
    split = 1000                                  # kurals 1-1000 to train my tokenizers, 1001-1330 to test
    ta_train, ta_test = "\n".join(tamil[:split]), "\n".join(tamil[split:])
    en_train, en_test = "\n".join(english[:split]), "\n".join(english[split:])

    def count(encode):
        ta, en = len(encode(ta_test)), len(encode(en_test))
        return {"tamil_tokens": ta, "english_tokens": en, "ratio": round(ta / en, 2),
                "tamil_chars_per_token": round(len(ta_test) / ta, 2),
                "english_chars_per_token": round(len(en_test) / en, 2)}

    rows = {"UTF-8 bytes (no merges)": count(lambda s: s.encode("utf-8"))}
    rows["My BPE 4k, trained on English"] = count(BPETokenizer().train(shakespeare_train, 4096).encode)
    both = BPETokenizer().train(ta_train + "\n" + en_train, 4096)
    rows["My BPE 4k, trained on Tamil + English"] = count(both.encode)
    for label, enc in tiktoken_encs.items():
        rows[label] = count(lambda s, e=enc: e.encode(s, disallowed_special=()))

    words_ta, words_en = len(ta_test.split()), len(en_test.split())
    sample_i = 1000                                # kural 1001
    examples = {"kural_number": sample_i + 1, "couplet": couplets[sample_i],
                "tamil": tamil[sample_i], "english": english[sample_i], "tokens": {}}
    for label, enc in [("My BPE 4k, trained on Tamil + English", both.encode)] + \
                      [(k, (lambda s, e=e: e.encode(s))) for k, e in tiktoken_encs.items()]:
        examples["tokens"][label] = {"tamil": len(enc(tamil[sample_i])), "english": len(enc(english[sample_i]))}
    meta = {"test_kurals": len(tamil) - split, "tamil_chars": len(ta_test), "english_chars": len(en_test),
            "tamil_words": words_ta, "english_words": words_en,
            "tamil_utf8_bytes_per_char": round(len(ta_test.encode()) / len(ta_test), 2),
            "english_utf8_bytes_per_char": round(len(en_test.encode()) / len(en_test), 2)}
    return rows, meta, examples, (ta_train, ta_test)


# ---------------------------------------------------------------- 4. the regex and Tamil
def pattern_effect(ta_train, ta_test):
    word = "எழுத்தெல்லாம்"                          # "all letters", from kural 1
    out = {"word": word,
           "gpt2_regex_pieces": re.findall(GPT2_PATTERN, word),
           "with_marks_pieces": re.findall(MARKS_PATTERN, word)}
    for name in ("gpt2", "gpt2+marks"):
        tok = BPETokenizer(name).train(ta_train, 4096)
        ids = tok.encode(ta_test)
        out[name] = {"tamil_test_tokens": len(ids), "chars_per_token": round(len(ta_test) / len(ids), 2),
                     "example_tokens": tok.token_strings(tok.encode(word))}
    return out


# ---------------------------------------------------------------- plots
def plot_sweep(rows):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = [r["vocab_size"] for r in rows]
    ys = [r["chars_per_token"] for r in rows]
    ax.plot(xs, ys, "o-", color=BLUE, lw=2)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("vocabulary size (log scale)")
    ax.set_ylabel("characters per token (higher = shorter sequences)")
    ax.set_title("BPE on Shakespeare: each doubling of the vocabulary buys less")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "compression_vs_vocab.png", dpi=150)
    plt.close(fig)


def plot_languages(rows):
    labels = list(rows)
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(labels) + 1.6))
    y = range(len(labels))
    en = [rows[l]["english_tokens"] for l in labels]
    ta = [rows[l]["tamil_tokens"] for l in labels]
    ax.barh([i + 0.2 for i in y], en, height=0.4, color=GREY, label="English explanation")
    ax.barh([i - 0.2 for i in y], ta, height=0.4, color=ORANGE, label="Tamil explanation (same meaning)")
    for i, l in enumerate(labels):
        ax.text(ta[i], i - 0.2, f"  {rows[l]['ratio']}x", va="center", fontsize=9, color=ORANGE, fontweight="bold")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("tokens for the same 330 Thirukkural explanations")
    ax.set_title("Same meaning, different price: tokens needed for Tamil vs English")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "tamil_vs_english.png", dpi=150)
    plt.close(fig)


def main():
    PLOTS.mkdir(exist_ok=True)
    train, val = load_shakespeare()
    tamil, english, couplets = load_kural()
    encs = load_tiktoken()
    results = {}

    print("1. characters vs words vs BPE")
    results["granularity"] = granularity(train, val)
    print("2. vocabulary size sweep")
    results["vocab_sweep"], results["learned_tokens"] = vocab_sweep(train, val)
    print("3. Tamil vs English")
    rows, meta, examples, (ta_train, ta_test) = language_cost(tamil, english, couplets, train, encs)
    results["tamil_vs_english"] = {"tokenizers": rows, "data": meta, "example": examples}
    for k, v in rows.items():
        print(f"  {k:40s} Tamil {v['tamil_tokens']:6d}  English {v['english_tokens']:6d}  ratio {v['ratio']}x")
    print("4. pre-tokenization regex and Tamil")
    results["regex_and_tamil"] = pattern_effect(ta_train, ta_test)

    plot_sweep(results["vocab_sweep"])
    plot_languages(rows)
    (ROOT / "results_tokenizer.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved results_tokenizer.json and plots/")


if __name__ == "__main__":
    main()

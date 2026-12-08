"""See how a piece of text is split into tokens.

    python tokenize_demo.py "ROMEO: What light through yonder window breaks?"
    python tokenize_demo.py "அகர முதல எழுத்தெல்லாம் ஆதி"

Uses tokenizers/shakespeare_4096.json (created by experiments.py) and OpenAI's tokenizers if tiktoken can load them.
"""
import sys
from pathlib import Path

from bpe import BPETokenizer

ROOT = Path(__file__).parent


def show(label, pieces):
    print(f"\n{label}: {len(pieces)} tokens")
    print(" | ".join(repr(p)[1:-1] for p in pieces))


def main():
    text = " ".join(sys.argv[1:]) or "அகர முதல எழுத்தெல்லாம் ஆதி / In the beginning was the letter A"
    print(f"text: {text}\ncharacters: {len(text)} | UTF-8 bytes: {len(text.encode('utf-8'))}")

    path = ROOT / "tokenizers" / "shakespeare_4096.json"
    if path.exists():
        tok = BPETokenizer.load(path)
        show("My BPE 4k (trained on Shakespeare)", tok.token_strings(tok.encode(text)))
    else:
        print("\n(run experiments.py first to create tokenizers/shakespeare_4096.json)")

    try:
        import tiktoken
        for name in ("gpt2", "cl100k_base", "o200k_base"):
            enc = tiktoken.get_encoding(name)
            ids = enc.encode(text, disallowed_special=())
            show(name, [enc.decode_single_token_bytes(i).decode("utf-8", "replace") for i in ids])
    except Exception as e:  # noqa: BLE001
        print(f"\n(OpenAI tokenizers unavailable: {type(e).__name__})")
    print("\n� = a token holding only part of a multi-byte character")


if __name__ == "__main__":
    main()

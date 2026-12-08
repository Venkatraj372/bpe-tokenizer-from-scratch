"""Byte-level Byte Pair Encoding (BPE) tokenizer, written from scratch.

The same algorithm family as GPT-2/3/4's tokenizers:
  1. Start from raw UTF-8 bytes: 256 base tokens, so any text in any language can be encoded (no "unknown").
  2. Split text into chunks with a regex (words, numbers, punctuation, spaces) so merges never cross word boundaries.
  3. Repeatedly find the most frequent adjacent pair of tokens and merge it into a new token.
  4. To encode new text, apply the learned merges in the order they were learned.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

import regex as re

# GPT-2's pre-tokenization pattern. \p{L} = letters, \p{N} = numbers.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# Same, but letters may be followed by combining marks (\p{M}). Tamil, Hindi and most Indian scripts write
# vowel signs and the virama (்) as combining marks, so without \p{M} GPT-2's pattern cuts words apart.
MARKS_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{N}\p{M}]+|\s+(?!\S)|\s+"""
PATTERNS = {"gpt2": GPT2_PATTERN, "gpt2+marks": MARKS_PATTERN, "none": None}


class BPETokenizer:
    def __init__(self, pattern: str = "gpt2+marks"):
        self.pattern_name = pattern
        self.pattern = PATTERNS[pattern]
        self._re = re.compile(self.pattern) if self.pattern else None
        self.merges = []                                  # list of (id_a, id_b), in learned order
        self.ranks = {}                                   # (id_a, id_b) -> new id
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self._cache = {}

    # ------------------------------------------------------------------ helpers
    @property
    def vocab_size(self):
        return len(self.vocab)

    def _chunks(self, text):
        return self._re.findall(text) if self._re else [text]

    # ------------------------------------------------------------------ training
    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """Learn vocab_size - 256 merges. Works on unique chunks weighted by frequency, and updates
        pair counts incrementally after each merge (only words containing the merged pair change)."""
        assert vocab_size >= 256, "vocab_size must be at least 256 (the byte alphabet)"
        self.merges, self.ranks = [], {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self._cache = {}

        chunk_counts = Counter(self._chunks(text))
        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts = Counter()
        where = defaultdict(set)                          # pair -> indices of words that (may) contain it
        for i, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(i)

        for new_id in range(256, vocab_size):
            if not pair_counts:
                break                                     # nothing left to merge (tiny corpus)
            best, count = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if count < 1:
                break
            for i in list(where[best]):
                w, f = words[i], freqs[i]
                if len(w) < 2:
                    continue
                # remove this word's old pairs
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                w = merge_ids(w, best, new_id)
                words[i] = w
                for p in zip(w, w[1:]):
                    pair_counts[p] += f
                    where[p].add(i)
            del where[best]
            pair_counts.pop(best, None)
            self.merges.append(best)
            self.ranks[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose and (new_id - 255) % 500 == 0:
                print(f"  merge {new_id - 255}: {self.vocab[new_id]!r} (count {count})")
        return self

    # ------------------------------------------------------------------ encode / decode
    def _encode_chunk(self, chunk: str):
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # the pair that was learned earliest gets merged first, exactly as during training
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = merge_ids(ids, pair, self.ranks[pair])
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str):
        out = []
        for chunk in self._chunks(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_strings(self, ids):
        """Readable pieces, e.g. ['The', ' king', ' is']. Pieces that split a multi-byte character show as �."""
        return [self.vocab[i].decode("utf-8", errors="replace") for i in ids]

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        Path(path).write_text(json.dumps({"pattern": self.pattern_name, "merges": self.merges}))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        tok = cls(d["pattern"])
        for new_id, (a, b) in enumerate(d["merges"], start=256):
            tok.merges.append((a, b))
            tok.ranks[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok


def merge_ids(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair` in ids with new_id (left to right)."""
    out, i, a, b = [], 0, pair[0], pair[1]
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

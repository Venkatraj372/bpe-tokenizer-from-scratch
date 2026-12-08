# Day 13 / 30: Building a BPE Tokenizer from Scratch (and Why Tamil Costs More)

Before a language model sees any text, a **tokenizer** chops it into pieces and turns them into numbers. Yesterday's [mini GPT](https://github.com/Venkatraj372/mini-gpt-from-scratch) used single characters. Real LLMs use **Byte Pair Encoding (BPE)**. Today I built a byte-level BPE tokenizer from scratch, the same algorithm family as GPT-2/GPT-4, and used it to answer three questions:

1. **How does vocabulary size trade off against sequence length?**
2. **Does the same meaning cost the same number of tokens in Tamil and English?** (It doesn't, and the reasons are fixable.)
3. **Does the tokenizer change how well the same model learns?**

Part of my **30 Days of AI** series. Previous: [Day 11 NER](https://github.com/Venkatraj372/ner-document-extraction) · [Day 12 mini GPT](https://github.com/Venkatraj372/mini-gpt-from-scratch) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## How BPE works ([`bpe.py`](bpe.py), ~150 lines)

1. Start with the 256 possible **bytes** of UTF-8, so any text in any language can be encoded, with no "unknown" token.
2. Split text into chunks with a regex (words, numbers, punctuation) so merges never glue words together.
3. Count every adjacent pair of tokens and **merge the most frequent pair into a new token**. Repeat until the vocabulary is the size you want.
4. To encode new text, apply the merges in the order they were learned.

The first merges learned on Shakespeare: `" t"`, `"he"`, `" a"`, `"ou"`, `" s"`, `" m"`, `"in"`, `" w"`, `"re"`, `"ha"`, then `" the"`. The longest tokens at 8,192: `" Northumberland"`, `" entertainment"`, `" understanding"`, `" BOLINGBROKE"`.

```
"ROMEO: What light through yonder window breaks?"
→ ['ROMEO', ':', ' What', ' light', ' through', ' yonder', ' wind', 'ow', ' breaks', '?']
```

## 1. Characters vs words vs BPE (Shakespeare, held-out last 10%)

| Tokenization | Vocabulary | Characters per token | Unknown tokens on new text |
|---|---|---|---|
| Characters | 65 | 1.00 | 0% |
| Words | 12,569 | 4.16 | **4.6%** (e.g. "Abhorred", "AEneas", "ARIEL") |
| **BPE** | 2,048 | 2.56 | **0%** |

Characters never hit an unknown word, but sequences are long. Words make sequences short, but any new word is unknown. BPE sits in between: common words become one token, and rare words are built from pieces.

## 2. Vocabulary size vs compression

![Compression vs vocabulary size](plots/compression_vs_vocab.png)

| Vocabulary | 256 (bytes) | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| Characters per token | 1.00 | 1.88 | 2.26 | 2.56 | 2.90 | 3.19 |
| Training time (my laptop) | 0.6 s | 2.1 s | 4.7 s | 11.2 s | 25.4 s | 55.7 s |

The first 256 merges nearly halve the sequence length. After that, each doubling of the vocabulary gains less, while the embedding table (and the output layer) keeps getting bigger. That trade-off is why GPT-2 stopped at 50k tokens and GPT-4o uses 200k.

## 3. Same meaning, different price: Tamil vs English

The test data: the **Thirukkural's 1,330 couplets**, each with a modern Tamil explanation and an English explanation of the same meaning. My tokenizers were trained on couplets 1–1,000 and tested on 1,001–1,330.

![Tamil vs English](plots/tamil_vs_english.png)

| Tokenizer | Tamil tokens | English tokens | Tamil costs |
|---|---|---|---|
| UTF-8 bytes (no merges) | 105,347 | 34,567 | 3.05x |
| My BPE 4k, trained on English only | 105,347 | 10,159 | **10.4x** |
| My BPE 4k, trained on Tamil + English | 11,323 | 10,848 | **1.04x** |
| GPT-2 tokenizer (50k vocab) | 105,267 | 8,165 | **12.9x** |
| GPT-4 tokenizer, `cl100k` (100k vocab) | 52,560 | 8,105 | **6.5x** |
| GPT-4o tokenizer, `o200k` (200k vocab) | 14,015 | 8,059 | **1.7x** |

One explanation, kural 1001 (same meaning in both languages):

| | Tamil | English |
|---|---|---|
| GPT-2 | 378 tokens | 37 tokens |
| GPT-4 | 192 tokens | 38 tokens |
| GPT-4o | 42 tokens | 38 tokens |

And the first line of the Thirukkural, `அகர முதல எழுத்தெல்லாம் ஆதி` (26 characters, 72 UTF-8 bytes), from `tokenize_demo.py`:

| Tokenizer | Tokens | Pieces |
|---|---|---|
| GPT-2 | 72 | one per byte: no Tamil merges at all |
| GPT-4 (`cl100k`) | 38 | mostly byte fragments |
| GPT-4o (`o200k`) | **9** | `அ` `கர` ` முதல` ` எழு` `த்த` `ெல்` `லாம்` ` ஆ` `தி` |

Why:
- **UTF-8 itself is unequal.** A Tamil character takes 3 bytes (2.7 on average here, counting spaces); an English letter takes 1.
- **A tokenizer only learns merges for text it was trained on.** The English-trained BPE learned *zero* Tamil merges, so Tamil falls back to raw bytes: 10x the tokens, which means 10x the API cost, a context window that's effectively 10x smaller, and slower generation.
- **Train on both languages and the gap closes:** 1.04x with the same 4k vocabulary.
- **OpenAI's own tokenizers show the same story over time:** GPT-2 charged Tamil 12.9x, GPT-4 6.5x, and GPT-4o 1.7x, thanks to a 200k vocabulary trained on more multilingual text plus the regex fix below. My 4k tokenizer trained on both languages beats GPT-4o on this test (1.04x), but only because it was trained on this exact kind of text.

### The hidden culprit: one regex

GPT-2's pre-tokenization regex treats a "word" as `\p{L}+` (letters). But Tamil vowel signs and the pulli (்) are Unicode **combining marks** (`\p{M}`), not letters, so the regex cuts every Tamil word apart **before BPE even starts**:

```
GPT-2 regex:   எழுத்தெல்லாம் → ['எழ', 'ு', 'த', '்', 'த', 'ெ', 'ல', '்', 'ல', 'ா', 'ம', '்']   (12 pieces)
+ \p{M} fix:   எழுத்தெல்லாம் → ['எழுத்தெல்லாம்']                                              (1 piece)
```

| BPE 4k trained on Tamil, regex used | Tamil test tokens | Characters per token |
|---|---|---|
| GPT-2's regex | 29,063 | 1.33 |
| **With combining marks (`[\p{L}\p{M}]+`)** | **10,287** | **3.76** |

**One character class = 2.8x fewer tokens.** OpenAI's newer `o200k` tokenizer (GPT-4o) includes `\p{M}` in its pattern.

## 4. Does the tokenizer change how well the model learns?

The Day 12 mini GPT (4 layers, 128-dim, 128-token context, 3,000 steps), trained three times with only the tokenizer changed. Scored in **bits per character**, because loss per token isn't comparable across tokenizers.

![Bits per character](plots/lm_bits_per_char.png)

| Tokenizer | Vocab | 128 tokens of context covers | Parameters | **Bits/char** |
|---|---|---|---|---|
| Characters | 65 | 128 characters | 818K | 2.486 |
| BPE | 512 | ~240 characters | 875K | 2.283 |
| **BPE** | **2,048** | **~328 characters** | 1.07M | **2.198** |

**Same model, same steps: BPE-2048 is 12% better per character than characters.** Each token carries more text, so the same 128-token window sees 2.6x more of the play, and each training step covers more text. The samples ([`samples_lm.md`](samples_lm.md)) show it: the character model writes `"Them distangents make to hearth his tribht conful hand"`, the BPE-2048 model writes `"And dart no more amended with her fortune's grave"` and puts in correct `JULIET:` speaker turns.

Caveat: the bigger vocabulary also adds parameters (the embedding grows from 8K to 262K), so the comparison is fair in steps and model shape but not in total parameter count.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

pytest -q                    # 18 tests, under a second
python experiments.py        # tokenizer experiments, ~1 min on CPU
python train_lm.py           # mini GPT x 3 tokenizers, ~5 min on a GPU
python tokenize_demo.py "அகர முதல எழுத்தெல்லாம் ஆதி"
```

## Files

| File | What it does |
|---|---|
| `bpe.py` | Byte-level BPE: training (incremental pair counts), encoding, decoding, save/load, regex patterns |
| `experiments.py` | Characters vs words vs BPE, vocabulary sweep, Tamil vs English, regex effect |
| `train_lm.py` | Trains the Day 12 GPT with characters, BPE-512 and BPE-2048, compared in bits per character |
| `model.py` | The mini GPT from Day 12 |
| `tokenize_demo.py` | Shows how any text is split by my tokenizer and by GPT's tokenizers |
| `test_bpe.py` | Round-trip on any text (Tamil, emoji, ₹), merge order, no merges across words, save/load, the Tamil regex bug |
| `CONCEPTS.md` | Notes and interview questions |

## Data
- Tiny Shakespeare (public domain), via [karpathy/char-rnn](https://github.com/karpathy/char-rnn).
- Thirukkural with modern Tamil and English explanations, via [tk120404/thirukkural](https://github.com/tk120404/thirukkural). Downloaded at run time, not included in this repo.

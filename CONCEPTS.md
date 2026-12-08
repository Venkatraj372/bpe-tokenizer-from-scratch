# Day 13: Core concepts

## 1. Why tokenize?
Models work on numbers from a fixed vocabulary. The tokenizer decides:
- how long sequences are, which drives compute (attention is O(n²)), cost per API call, and how much text fits in the context window
- what the model has to learn: with characters it has to learn spelling, and with words it can't handle new words.

## 2. Levels of tokenization
| | Vocabulary | Sequence length | Unknown words |
|---|---|---|---|
| Characters / bytes | tiny (65–256) | very long | none |
| Words | huge (100k+) | short | common ("OOV" problem) |
| **Subwords (BPE, WordPiece, Unigram)** | 30k–200k | medium | none (with byte fallback) |

## 3. BPE (Byte Pair Encoding)
Originally a 1994 compression algorithm, used for NMT by Sennrich et al. (2016) and in GPT-2 onwards.
- **Training:** start from bytes. Repeatedly merge the most frequent adjacent pair into a new token, and record the merge order.
- **Encoding:** apply the merges in learned order (rank = priority). Encoding is deterministic.
- **Byte-level** (GPT-2): the base alphabet is 256 bytes, so there is never an unknown token. Emoji and any script work, at worst as raw bytes.
- **Efficient training:** count unique chunks with their frequencies, and after each merge update pair counts only for the words that contained the merged pair.

## 4. Other subword algorithms
- **WordPiece** (BERT): like BPE, but merges the pair that most increases the likelihood of the training data (score = count(ab) / (count(a) · count(b))). Uses `##` for continuation pieces.
- **Unigram LM** (SentencePiece, T5, Llama 1/2): start with a large vocabulary and prune the tokens that matter least. Encoding picks the most probable segmentation.
- **SentencePiece**: a library that treats the input as a raw stream (spaces become `▁`) and needs no language-specific pre-tokenizer. Supports BPE and Unigram.

## 5. Pre-tokenization
A regex splits text into chunks before BPE, so merges stay inside words (no `"dog."` or `"the cat"` tokens), and so numbers, spaces and contractions are handled consistently.
- GPT-2: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
- **Pitfall:** `\p{L}` (letters) excludes `\p{M}` (combining marks): vowel signs and the virama in Tamil, Hindi, Telugu, Kannada, Malayalam, Bengali and others. Words get split at every mark, so BPE can never learn whole-word tokens for those languages. GPT-4o's `o200k` pattern includes `\p{M}`.
- GPT-4 also splits digits into groups of 1–3, which helps arithmetic consistency.

## 6. Tokenizer fairness across languages
- UTF-8 uses 1 byte per English letter and 3 per Tamil or Devanagari character.
- Merges follow the training data. If it's mostly English, other languages get few merges, so many more tokens for the same meaning. That means higher API cost, a smaller effective context, slower generation and often worse quality.
- Fixes: multilingual training data, larger vocabularies (cl100k → o200k), language-aware pre-tokenization, and Indic-specific tokenizers (e.g. those built for Indian-language LLMs).

## 7. Evaluating and comparing
- **Compression**: characters (or bytes) per token. **Fertility**: tokens per word.
- **Language-model loss is per token**, so compare across tokenizers using **bits per character or per byte**: `loss_per_token / ln 2 × tokens / chars`.
- A bigger vocabulary means shorter sequences and more context per window, but a larger embedding and output matrix (vocab × d_model each, often tied) and rarer tokens that each get fewer training examples.

## 8. Tokenization quirks that show up in LLM behaviour
- **Counting letters** ("how many r's in strawberry"): the model sees tokens, not letters.
- **Arithmetic**: numbers split inconsistently ("1234" vs "12" + "34").
- **Trailing spaces and glitch tokens**: " SolidGoldMagikarp" was a token that barely appeared in training, so its embedding was never trained.
- **Code**: whitespace handling matters (GPT-4 merges runs of spaces).
- **Special tokens** (`<|endoftext|>`, chat-role markers) must not be created by user text. That's why `tiktoken` refuses them by default.

## 9. Interview questions
1. Why do LLMs use subword tokenization instead of words or characters?
2. Walk through BPE training and encoding. Why does merge order matter?
3. What does "byte-level" buy you?
4. BPE vs WordPiece vs Unigram: what's the difference?
5. Why can't you compare perplexity between two models with different tokenizers? What do you compare instead?
6. Why might a non-English user pay more for the same API request?
7. What's the trade-off in choosing vocabulary size?
8. Why do LLMs struggle to count the letters in a word?

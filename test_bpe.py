"""Tests for the from-scratch BPE tokenizer. Run: pytest -q  (a few seconds, no downloads)."""
import pytest
import regex as re

from bpe import GPT2_PATTERN, MARKS_PATTERN, BPETokenizer, merge_ids

TEXT = ("the cat sat on the mat. the cat ate the rat. "
        "There, then, the theatre! " * 30
        + "தமிழ் மொழி இனிமையான மொழி. அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு. " * 10)


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(TEXT, 340)


def test_merge_ids_basic_and_non_overlapping():
    assert merge_ids([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]
    assert merge_ids([5, 5, 5], (5, 5), 7) == [7, 5]          # left to right, no overlap
    assert merge_ids([1], (1, 2), 9) == [1]


def test_untrained_tokenizer_is_raw_bytes():
    t = BPETokenizer()
    s = "Hi தமிழ்"
    assert t.encode(s) == list(s.encode("utf-8"))
    assert t.decode(t.encode(s)) == s


def test_vocab_size_and_merge_count(tok):
    assert tok.vocab_size == 340
    assert len(tok.merges) == 340 - 256


def test_first_merge_is_most_frequent_pair():
    t = BPETokenizer("none").train("aaab" * 10 + "cd", 257)
    assert t.vocab[256] == b"aa"


@pytest.mark.parametrize("s", [
    "the cat sat on the mat.",
    "Completely unseen words: zebra, quixotic, 2026!",
    "அகர முதல எழுத்தெல்லாம் ஆதி",
    "emoji 🤖 and symbols ₹1,85,400 \t tabs\nnewlines\n\n",
    "",
])
def test_round_trip_any_text(tok, s):
    """Byte-level BPE never has unknown tokens: anything encodes and decodes back exactly."""
    assert tok.decode(tok.encode(s)) == s


def test_learned_tokens_compress_training_text(tok):
    ids = tok.encode(TEXT)
    assert len(ids) < len(TEXT.encode("utf-8")) / 2.5
    assert " the" in tok.token_strings(tok.encode(" the cat"))


def test_merges_dont_cross_chunk_boundaries(tok):
    """With a pre-tokenization regex, no token may contain a word plus the next word's leading space."""
    for i in range(256, tok.vocab_size):
        piece = tok.vocab[i].decode("utf-8", "replace")
        assert not re.search(r"\w \w", piece), piece


def test_encode_matches_training_segmentation():
    """Encoding the training text must reproduce what training built (merge order = rank order)."""
    t = BPETokenizer("none").train("abababab cdcd abab", 260)
    ids = t.encode("abababab")
    assert t.decode(ids) == "abababab"
    assert len(ids) <= 2


def test_save_load_identical(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    t2 = BPETokenizer.load(p)
    s = "the theatre and தமிழ் மொழி"
    assert t2.encode(s) == tok.encode(s)
    assert t2.vocab == tok.vocab


def test_training_is_deterministic():
    a = BPETokenizer().train(TEXT, 320)
    b = BPETokenizer().train(TEXT, 320)
    assert a.merges == b.merges


def test_stops_when_nothing_left_to_merge():
    t = BPETokenizer().train("ab", 1000)
    assert t.vocab_size == 257


def test_gpt2_regex_breaks_tamil_words_marks_regex_keeps_them():
    word = "எழுத்தெல்லாம்"
    assert len(re.findall(GPT2_PATTERN, word)) > 5        # split at every vowel sign / virama
    assert re.findall(MARKS_PATTERN, word) == [word]


def test_english_only_tokenizer_gives_tamil_no_merges():
    t = BPETokenizer().train("the cat sat on the mat " * 50, 300)
    s = "தமிழ்"
    assert len(t.encode(s)) == len(s.encode("utf-8"))      # falls back to raw bytes: 3 per Tamil character


def test_partial_utf8_tokens_shown_as_replacement_char():
    t = BPETokenizer()
    pieces = t.token_strings(t.encode("த"))
    assert len(pieces) == 3 and all(p == "�" for p in pieces)

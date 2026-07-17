from dedup import normalize, words, exact_hash, word_ngrams, shingles


def test_normalize_collapses_whitespace_and_lowercases():
    assert normalize("  Hello   WORLD \n") == "hello world"


def test_words_extracts_alnum_tokens():
    assert words("Hello, world! 123") == ["hello", "world", "123"]


def test_exact_hash_is_stable_and_normalization_invariant():
    a = exact_hash("The Quick Brown Fox")
    b = exact_hash("the   quick brown   fox")
    assert a == b
    assert isinstance(a, str) and len(a) == 32  # blake2b digest_size=16 -> 32 hex


def test_exact_hash_differs_for_different_text():
    assert exact_hash("alpha beta") != exact_hash("alpha gamma")


def test_word_ngrams_count():
    toks = ["a", "b", "c", "d"]
    grams = word_ngrams(toks, 2)  # (a,b),(b,c),(c,d)
    assert len(grams) == 3


def test_word_ngrams_too_few_tokens_is_empty():
    assert word_ngrams(["a"], 2) == set()


def test_shingles_count_and_type():
    toks = ["a", "b", "c", "d"]
    sh = shingles(toks, 3)  # "a b c", "b c d"
    assert len(sh) == 2
    assert all(isinstance(s, bytes) for s in sh)

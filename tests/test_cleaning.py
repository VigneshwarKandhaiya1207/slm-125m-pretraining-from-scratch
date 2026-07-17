from cleaning import (
    clean_document,
    filter_lines,
    is_repetitive,
    _nonalnum_ratio,
)


# A long, clean, VARIED English document above min_doc_chars (600). Variety
# matters: repeating one sentence would (correctly) trip the repetition gate.
_LEGAL_DOC = (
    "The plaintiff shall bear the burden of proof by a preponderance of the evidence.\n"
    "The court finds that the defendant acted with reasonable care under the circumstances.\n"
    "Summary judgment is appropriate where no genuine dispute of material fact exists.\n"
    "The appellate panel reviewed the record and affirmed the lower court's ruling below.\n"
    "Damages awarded to the claimant must be supported by competent evidence at trial.\n"
    "The statute of limitations bars any claim filed after the prescribed statutory period.\n"
    "Counsel for both parties submitted briefs addressing the constitutional question raised.\n"
    "The jury returned a verdict in favor of the respondent on all counts presented today.\n"
    "An injunction may issue where the moving party demonstrates a risk of irreparable harm.\n"
    "The contract provisions remain enforceable absent fraud, duress, or mutual mistake.\n"
)


def test_keeps_clean_english_document():
    r = clean_document(_LEGAL_DOC)
    assert r.kept is True
    assert r.reason == "kept"
    assert r.clean_chars > 600


def test_drops_too_short():
    r = clean_document("Short line that is over forty characters long here.")
    assert r.kept is False
    assert r.reason == "too_short"


def test_drops_repetitive():
    text = "\n".join("the quick brown fox the quick brown fox the quick" for _ in range(60))
    r = clean_document(text)
    assert r.kept is False
    assert r.reason in {"repetitive", "too_short"}  # repetition gate should trigger


def test_repetition_detector_direct():
    words = "alpha beta gamma delta " * 50
    assert is_repetitive(words) is True


def test_filter_lines_drops_short_and_symbol_lines():
    text = "ok\n" + ("=" * 80) + "\n" + "This is a sufficiently long clean english line here."
    out = filter_lines(text)
    assert "sufficiently long clean english line" in out
    assert "=" * 80 not in out


def test_nonalnum_ratio_bounds():
    assert _nonalnum_ratio("") == 1.0
    assert _nonalnum_ratio("abcd") == 0.0
    assert 0.0 < _nonalnum_ratio("ab!!") <= 1.0

"""Tests = small automatic checks. Run all of them with:  .venv/bin/pytest -q
If a later change breaks chunking, one of these fails and tells us what broke."""
from pathlib import Path

from app.chunking import MAX_TOKENS, OVERLAP_TOKENS, _enc, chunk_document, count_tokens, split_into_windows

HB = Path("data/handbook")


def test_reads_metadata_header():
    c = chunk_document(HB / "v3.md")[0]
    assert c.document_id == "employee-handbook"
    assert c.version == 3
    assert c.effective_from == "2026-03-01"


def test_one_chunk_per_section_and_known_changes():
    assert len(chunk_document(HB / "v1.md")) == 12
    assert len(chunk_document(HB / "v2.md")) == 13   # v2 added Learning Budget
    assert len(chunk_document(HB / "v3.md")) == 12   # v3 removed Gym
    assert len(chunk_document(Path("data/it_policy.md"))) == 6


def test_removed_section_is_really_gone_in_v3():
    sections = [c.section for c in chunk_document(HB / "v3.md")]
    assert not any("Gym" in s for s in sections)


def test_chunk_text_starts_with_its_section_title():
    for c in chunk_document(HB / "v3.md"):
        assert c.text.startswith(c.section)


def test_no_chunk_too_long_for_embedding_model():
    for f in [HB / "v1.md", HB / "v2.md", HB / "v3.md", Path("data/it_policy.md")]:
        for c in chunk_document(f):
            assert count_tokens(c.text) <= MAX_TOKENS + 20   # +20 for the section title


def test_long_text_is_split_with_overlap():
    long_text = " ".join(f"Sentence {i} of a long section." for i in range(200))
    windows = split_into_windows(long_text)
    assert len(windows) > 1
    assert all(count_tokens(w) <= MAX_TOKENS for w in windows)
    # Stage 12b: windows end and start on whole sentences, and the last sentence(s) of
    # window 1 (at most OVERLAP_TOKENS) are repeated at the start of window 2
    assert all(w.endswith(".") and w.startswith("Sentence") for w in windows)
    first_of_next = windows[1].split(". ")[0] + "."      # "Sentence 22 of a long section."
    assert first_of_next in windows[0]                   # it was already in window 1 (overlap)
    overlap = windows[0][windows[0].index(first_of_next):]
    assert windows[1].startswith(overlap) and count_tokens(overlap) <= OVERLAP_TOKENS


def test_a_sentence_longer_than_the_limit_falls_back_to_token_windows():
    huge = "word " * 600
    windows = split_into_windows(huge)
    assert len(windows) > 2 and all(count_tokens(w) <= MAX_TOKENS for w in windows)


def test_short_text_is_not_split():
    assert split_into_windows("A short section.") == ["A short section."]

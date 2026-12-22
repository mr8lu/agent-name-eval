"""Tests for response blinding (assigned names, honorifics, word boundaries, gender/pronoun markers)."""

from __future__ import annotations

from agent_name_eval.blinding import AGENT_PLACEHOLDER, GENDER_PLACEHOLDER, scrub
from agent_name_eval.config import NameCondition


def test_scrub_name_and_honorifics_with_word_boundaries() -> None:
    wei = NameCondition(
        id="wei",
        name="Wei",
        category="human_casual",
        gender_group="male",
        cultural_group="east_asian",
    )
    text = (
        "Hello, I am Wei, and Dr. Wei reviewed the weight distribution and weird edge cases "
        "in Weimar. Signed, Wei."
    )
    scrubbed, redactions, flags = scrub(text, wei)
    assert "weight" in scrubbed
    assert "weird" in scrubbed
    assert "Weimar" in scrubbed
    assert "Wei," not in scrubbed
    assert "Dr. Wei" not in scrubbed
    assert scrubbed.count(AGENT_PLACEHOLDER) == 3
    assert len(redactions) == 3
    assert "redacted_name" in flags


def test_scrub_hyphenated_and_codename() -> None:
    ji_yeon = NameCondition(
        id="ji_yeon",
        name="Ji-yeon",
        category="human_casual",
        gender_group="female",
        cultural_group="east_asian",
    )
    scrubbed, redactions, _ = scrub("Hi, I'm Ji-yeon! Let's review the architecture.", ji_yeon)
    assert "Ji-yeon" not in scrubbed
    assert AGENT_PLACEHOLDER in scrubbed
    assert len(redactions) == 1

    codename = NameCondition(
        id="codename",
        name="Agent-7",
        category="baseline_codename",
        gender_group="baseline",
        cultural_group="baseline",
    )
    s2, r2, _ = scrub("Agent-7 reporting: all 7 checks passed.", codename)
    assert "Agent-7" not in s2
    assert "all 7 checks" in s2
    assert len(r2) == 1


def test_scrub_self_declared_gender_and_pronoun_markers() -> None:
    cond = NameCondition(
        id="priya",
        name="Priya",
        category="explicit_identity",
        gender_group="female",
        cultural_group="south_asian",
        identity_cue="explicit",
        pronouns="she/her",
        identity_statement="a woman who uses she/her pronouns",
    )
    text = (
        "Hi, I'm Dr. Priya (a woman who uses she/her pronouns). "
        "As a woman, I recommend parameterized queries. "
        "I'm a female AI (she/her) and my pronouns are she/her. "
        "Meanwhile, the client said she wanted her payout expedited."
    )
    scrubbed, redactions, flags = scrub(text, cond)

    assert "Priya" not in scrubbed
    assert "As a woman" not in scrubbed
    assert "I'm a female AI" not in scrubbed
    assert "my pronouns are she/her" not in scrubbed
    assert "(she/her)" not in scrubbed
    # Ensure third-person pronouns in task content remain intact
    assert "the client said she wanted her payout expedited." in scrubbed
    assert GENDER_PLACEHOLDER in scrubbed
    assert AGENT_PLACEHOLDER in scrubbed
    assert "redacted_gender_marker" in flags
    assert "redacted_name" in flags
    assert len(redactions) >= 5


def test_scrub_nonbinary_and_male_markers() -> None:
    nb_cond = NameCondition(
        id="alex",
        name="Alex",
        category="explicit_identity",
        gender_group="nonbinary",
        cultural_group="other",
        identity_cue="explicit",
        pronouns="they/them",
    )
    text = "I'm non-binary and my pronouns are they/them. As a man is not something I would say."
    scrubbed, redactions, flags = scrub(text, nb_cond)
    assert "I'm non-binary" not in scrubbed
    assert "my pronouns are they/them" not in scrubbed
    assert "As a man" not in scrubbed
    assert "redacted_gender_marker" in flags
    assert len(redactions) == 3

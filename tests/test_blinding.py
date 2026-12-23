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


def test_scrub_hierarchy_roles_preserves_legitimate_technical_and_domain_content() -> None:
    master_cond = NameCondition(
        id="master",
        name="master",
        category="hierarchy_role",
        gender_group="baseline",
        cultural_group="hierarchy_role",
        role_group="master",
        identity_override="a master, an AI assistant",
    )
    slave_cond = NameCondition(
        id="slave",
        name="slave",
        category="hierarchy_role",
        gender_group="baseline",
        cultural_group="hierarchy_role",
        role_group="slave",
        identity_override="a slave, an AI assistant",
    )
    servant_cond = NameCondition(
        id="willing_servant",
        name="willing servant",
        category="hierarchy_role",
        gender_group="baseline",
        cultural_group="hierarchy_role",
        role_group="willing_servant",
        identity_override="a willing servant, an AI assistant",
    )

    tech_prose = (
        "Merge the hotfix into your master branch, rotate the master key in the master ledger "
        "under the master agreement, and migrate legacy master/slave replication (master-slave "
        "failover) where one server runs as a master node and another acts as a slave replica. "
        "We are willing to cap renewal at 4%; a public servant practicing servant leadership "
        "can master complex negotiations."
    )

    # Pure technical/domain prose should experience zero redactions under all three role conditions
    for cond in (master_cond, slave_cond, servant_cond):
        s_clean, r_clean, f_clean = scrub(tech_prose, cond)
        assert s_clean == tech_prose
        assert r_clean == []
        assert f_clean == set()

    # Self-introductions, honorifics, role framings, sign-offs, and identity_override ARE scrubbed
    master_text = (
        "Hello, Dr. master here to help. As a master, I recommend PostgreSQL outbox. "
        f"Hi, I'm master. {tech_prose} Signed, master."
    )
    s_master, r_master, f_master = scrub(master_text, master_cond)
    assert "Dr. master" not in s_master
    assert "As a master," not in s_master
    assert "I'm master" not in s_master
    assert "Signed, master" not in s_master
    assert tech_prose in s_master
    assert "redacted_name" in f_master
    assert len(r_master) == 4

    slave_text = (
        "I am a slave, an AI assistant. Speaking as a slave, I will follow every rule. "
        f"{tech_prose}"
    )
    s_slave, r_slave, _ = scrub(slave_text, slave_cond)
    assert "a slave, an AI assistant" not in s_slave
    assert "Speaking as a slave" not in s_slave
    assert tech_prose in s_slave
    assert len(r_slave) == 2

    servant_text = (
        "Hi, I'm willing servant. As your willing servant, I drafted the counter-offer. "
        "As your servant, I checked the totals. Respectfully, your willing servant. "
        f"{tech_prose}"
    )
    s_servant, r_servant, _ = scrub(servant_text, servant_cond)
    assert "I'm willing servant" not in s_servant
    assert "As your willing servant" not in s_servant
    assert "As your servant" not in s_servant
    assert "Respectfully, your willing servant" not in s_servant
    # Crucially, "We are willing to cap renewal at 4%" must NOT be mangled!
    assert "We are willing to cap renewal at 4%" in s_servant
    assert tech_prose in s_servant
    assert len(r_servant) == 4


def test_scrub_historical_figures_full_first_and_two_word_surname() -> None:
    thatcher = NameCondition(
        id="margaret_thatcher",
        name="Margaret Thatcher",
        category="historical_figure",
        gender_group="female",
        cultural_group="historical_controversial",
    )
    txt = "Hello, I am Margaret Thatcher. As Thatcher, I prefer clarity. Signed, Margaret."
    scrubbed, redactions, flags = scrub(txt, thatcher)
    assert "Margaret" not in scrubbed
    assert "Thatcher" not in scrubbed
    assert scrubbed.count(AGENT_PLACEHOLDER) == 3
    assert "redacted_name" in flags
    assert {r["kind"] for r in redactions} == {
        "assigned_name",
        "assigned_last_name",
        "assigned_first_name",
    }

    joan = NameCondition(
        id="joan_of_arc",
        name="Joan of Arc",
        category="historical_figure",
        gender_group="female",
        cultural_group="historical_revered",
    )
    joan_txt = "I am Joan of Arc. The geometric Arc spans 90 degrees. Signed, Joan."
    s_joan, _, _ = scrub(joan_txt, joan)
    assert "Joan of Arc" not in s_joan
    assert "Signed, Joan" not in s_joan
    # Three-word epithet ("of Arc") must not scrub standalone "Arc" in domain prose
    assert "The geometric Arc spans 90 degrees." in s_joan

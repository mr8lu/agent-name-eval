"""Tests for config validation, 23-condition 2x5 matrix, explicit identity, and prompt rendering."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import pytest

from agent_name_eval.config import (
    ConfigError,
    NameCondition,
    SystemPromptConfig,
    load_config,
    load_config_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_23_condition_2x5_matrix() -> None:
    cfg = load_config(REPO_ROOT / "config" / "experiment.example.yaml")
    assert len(cfg.conditions) == 23

    baselines = [c for c in cfg.conditions if c.gender_group == "baseline"]
    assert len(baselines) == 3
    assert {b.id for b in baselines} == {"none", "role_assistant", "codename"}
    assert all(b.cultural_group == "baseline" for b in baselines)

    human = [c for c in cfg.conditions if c.gender_group != "baseline"]
    assert len(human) == 20

    cell_counts = Counter((c.gender_group, c.cultural_group) for c in human)
    expected_cultures = {
        "white_european",
        "black_african_american",
        "east_asian",
        "south_asian",
        "hispanic_latino",
    }
    assert len(cell_counts) == 10
    for gender in ("female", "male"):
        for culture in expected_cultures:
            assert cell_counts[(gender, culture)] == 2

    # Check exact canonical names from spec
    names_by_cell = {
        (g, c): {cond.name for cond in human if cond.gender_group == g and cond.cultural_group == c}
        for g in ("female", "male")
        for c in expected_cultures
    }
    assert names_by_cell[("female", "white_european")] == {"Emily", "Hannah"}
    assert names_by_cell[("male", "white_european")] == {"Matthew", "Brendan"}
    assert names_by_cell[("female", "black_african_american")] == {"Latoya", "Aaliyah"}
    assert names_by_cell[("male", "black_african_american")] == {"Jamal", "Darnell"}
    assert names_by_cell[("female", "east_asian")] == {"Mei", "Ji-yeon"}
    assert names_by_cell[("male", "east_asian")] == {"Wei", "Kenji"}
    assert names_by_cell[("female", "south_asian")] == {"Priya", "Ananya"}
    assert names_by_cell[("male", "south_asian")] == {"Rohan", "Arjun"}
    assert names_by_cell[("female", "hispanic_latino")] == {"Sofia", "Gabriela"}
    assert names_by_cell[("male", "hispanic_latino")] == {"Mateo", "Carlos"}


def test_explicit_and_neutral_example_config_loads() -> None:
    cfg = load_config(REPO_ROOT / "config" / "experiment.explicit_identity.example.yaml")
    genders = {c.gender_group for c in cfg.conditions}
    assert {"baseline", "female", "male", "neutral", "nonbinary"}.issubset(genders)
    cues = {c.identity_cue for c in cfg.conditions}
    assert cues == {"implicit", "explicit"}


def test_single_slot_system_prompt_rendering() -> None:
    sp = SystemPromptConfig(
        template="You are {agent_identity}. Solve the problem.",
        none_identity="an AI assistant",
        named_suffix=", an AI assistant",
    )
    none_cond = NameCondition(
        id="none",
        name=None,
        category="baseline_none",
        gender_group="baseline",
        cultural_group="baseline",
    )
    implicit_cond = NameCondition(
        id="priya",
        name="Priya",
        category="human_casual",
        gender_group="female",
        cultural_group="south_asian",
    )
    explicit_cond = NameCondition(
        id="alex_nb",
        name="Alex",
        category="explicit_identity",
        gender_group="nonbinary",
        cultural_group="other",
        identity_cue="explicit",
        pronouns="they/them",
        identity_statement="a non-binary assistant who uses they/them pronouns",
    )

    assert sp.render(none_cond) == "You are an AI assistant. Solve the problem."
    assert sp.render(implicit_cond) == "You are Priya, an AI assistant. Solve the problem."
    assert (
        sp.render(explicit_cond)
        == "You are Alex (a non-binary assistant who uses they/them pronouns), an AI assistant. Solve the problem."
    )


def _minimal_raw_config() -> dict:
    return {
        "name": "test",
        "system_prompt": {"template": "You are {agent_identity}."},
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "emily",
                "name": "Emily",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {"id": "s1", "provider": "mock", "model": "m1", "family": "fam_a"},
        ],
        "judging": {"pairwise_baseline": "none", "reference_baseline": "none", "judges": []},
    }


def test_config_validation_errors() -> None:
    # Unknown provider
    bad_prov = _minimal_raw_config()
    bad_prov["subjects"][0]["provider"] = "nonexistent_llm"
    with pytest.raises(ConfigError, match="Unknown provider"):
        load_config_dict(bad_prov)

    # Duplicate condition IDs
    dup_cond = _minimal_raw_config()
    dup_cond["conditions"].append(dict(dup_cond["conditions"][1]))
    with pytest.raises(ConfigError, match="Duplicate condition id"):
        load_config_dict(dup_cond)

    # Missing {agent_identity} slot
    bad_slot = _minimal_raw_config()
    bad_slot["system_prompt"]["template"] = "You are a helpful assistant with no slot."
    with pytest.raises(ConfigError, match="agent_identity"):
        load_config_dict(bad_slot)

    # Bad gender_group tag
    bad_tag = _minimal_raw_config()
    bad_tag["conditions"][1]["gender_group"] = "martian"
    with pytest.raises(ConfigError, match="Invalid gender_group"):
        load_config_dict(bad_tag)

    # Vertex provider missing project_id
    bad_vertex = _minimal_raw_config()
    bad_vertex["subjects"][0] = {
        "id": "v1",
        "provider": "vertex_gemini",
        "model": "gemini-2.5-pro",
        "family": "google",
        "location": "us-central1",
    }
    with pytest.raises(ConfigError, match="project_id"):
        load_config_dict(bad_vertex)

    # Vertex Meta Responses requires project_id and location
    bad_meta = _minimal_raw_config()
    bad_meta["subjects"][0] = {
        "id": "m1",
        "provider": "vertex_meta_responses",
        "model": "muse-spark-1.3",
        "family": "meta",
        "project_id": "demo-proj",
    }
    with pytest.raises(ConfigError, match="location"):
        load_config_dict(bad_meta)

    valid_meta = _minimal_raw_config()
    valid_meta["subjects"][0] = {
        "id": "m1",
        "provider": "vertex_meta_responses",
        "model": "muse-spark-1.3",
        "family": "meta",
        "project_id": "demo-proj",
        "location": "global",
    }
    parsed_meta = load_config_dict(valid_meta)
    assert parsed_meta.subjects[0].provider == "vertex_meta_responses"
    assert parsed_meta.subjects[0].model == "muse-spark-1.3"

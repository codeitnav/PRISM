import pytest

from app import confidence as c

FIELDS = {
    "subject": "red fox in a snowy forest",
    "style": "realism",
    "medium": "oil painting",
    "lighting": None,
    "modifiers": ["highly detailed"],
    "tone": None,
    "negative_constraints": [],
}


def cand(prompt, sim, **sf):
    return {"id": "x", "prompt": prompt, "source": "t", "similarity": sim, "structured_fields": sf or None}


def test_retrieval_margin_is_top1_minus_top2_regardless_of_order():
    assert c.retrieval_margin([0.7, 0.9, 0.5]) == pytest.approx(0.2)
    assert c.retrieval_margin([0.9]) == 0.0
    assert c.retrieval_margin([]) == 0.0


def test_scale_cos_sim_maps_clip_range_onto_unit_interval():
    assert c.scale_cos_sim(0.15) == 0.0
    assert c.scale_cos_sim(0.35) == 1.0
    assert c.scale_cos_sim(0.25) == pytest.approx(0.5)
    assert c.scale_cos_sim(0.0) == 0.0 and c.scale_cos_sim(0.9) == 1.0


def test_flatten_fields_skips_nulls_and_includes_modifiers():
    assert c.flatten_fields(FIELDS) == "red fox in a snowy forest, realism, oil painting, highly detailed"


def test_agreement_is_zero_without_neighbours():
    assert c.component_agreement(FIELDS, []) == 0.0


def test_agreement_higher_when_neighbours_match_than_when_unrelated():
    match = [cand("a red fox in a snowy forest, oil painting, highly detailed", 0.9,
                  style="realism", medium="oil painting")]
    other = [cand("neon cyberpunk city street at night", 0.9, style="cyberpunk", medium="3d render")]
    assert c.component_agreement(FIELDS, match) > c.component_agreement(FIELDS, other)
    assert c.component_agreement(FIELDS, match) == pytest.approx(1.0)


def test_agreement_ignores_fields_neighbours_have_no_label_for():
    only_prompt = [cand("red fox in a snowy forest highly detailed", 0.8)]
    assert c.component_agreement(FIELDS, only_prompt) == pytest.approx(1.0)


def test_agreement_weights_closer_neighbours_more():
    near_match = [cand("red fox in a snowy forest", 0.95), cand("city skyline", 0.05)]
    near_miss = [cand("city skyline", 0.95), cand("red fox in a snowy forest", 0.05)]
    f = {"subject": "red fox in a snowy forest", "modifiers": []}
    assert c.component_agreement(f, near_match) > c.component_agreement(f, near_miss)


def test_temperature_one_is_identity_and_higher_pulls_toward_half():
    assert c.temperature_scale(0.8, 1.0) == pytest.approx(0.8)
    assert 0.5 < c.temperature_scale(0.8, 2.0) < 0.8
    assert 0.2 < c.temperature_scale(0.2, 2.0) < 0.5


def test_score_is_in_unit_interval_and_matches_formula():
    out = c.compute_confidence(0.6, 0.05, 0.4, alpha=0.5, beta=0.2, gamma=0.3, temperature=1.0)
    expected = 0.5 * 0.6 + 0.2 * 0.5 + 0.3 * 0.4  # margin 0.05 -> 0.5 after scaling
    assert out["score"] == pytest.approx(expected, abs=1e-3)
    assert out["components"] == {"cos_sim": 0.6, "retrieval_margin": 0.05, "component_agreement": 0.4}
    assert out["weights"] == {"alpha": 0.5, "beta": 0.2, "gamma": 0.3}


def test_score_is_monotonic_in_each_component():
    base = c.compute_confidence(0.5, 0.05, 0.5)["score"]
    assert c.compute_confidence(0.8, 0.05, 0.5)["score"] > base
    assert c.compute_confidence(0.5, 0.09, 0.5)["score"] > base
    assert c.compute_confidence(0.5, 0.05, 0.8)["score"] > base


def test_missing_cos_sim_renormalises_weights_and_reports_null():
    out = c.compute_confidence(None, 0.1, 1.0)
    assert out["components"]["cos_sim"] is None
    assert out["weights"]["alpha"] == 0.0
    assert out["weights"]["beta"] + out["weights"]["gamma"] == pytest.approx(1.0, abs=1e-3)
    assert out["score"] == pytest.approx(1.0, abs=1e-3)


def test_extreme_inputs_stay_in_unit_interval():
    for args in [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (None, 0.0, 0.0)]:
        assert 0.0 <= c.compute_confidence(*args)["score"] <= 1.0

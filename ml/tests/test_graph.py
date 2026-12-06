import numpy as np
import pytest

from app.graph import build_graph


def cand(cid, prompt="a prompt", sim=0.8, style=None, medium=None):
    sf = {"style": style, "medium": medium} if (style or medium) else None
    return {"id": cid, "prompt": prompt, "source": "t", "similarity": sim,
            "structured_fields": sf, "thumbnail_url": None}


def test_input_node_comes_first_and_has_no_prompt():
    g = build_graph([cand("a")])
    assert g["nodes"][0]["id"] == "input" and g["nodes"][0]["type"] == "input"
    assert g["nodes"][0]["prompt"] is None


def test_one_candidate_node_and_input_edge_per_candidate_with_similarity_weight():
    g = build_graph([cand("a", sim=0.9), cand("b", sim=0.7)])
    assert [n["id"] for n in g["nodes"]] == ["input", "a", "b"]
    assert {(e["source"], e["target"]): e["weight"] for e in g["edges"]} == {
        ("input", "a"): 0.9, ("input", "b"): 0.7}


def test_without_pairwise_only_input_edges_are_emitted():
    g = build_graph([cand("a"), cand("b"), cand("c")])
    assert all(e["source"] == "input" for e in g["edges"])


def test_candidate_edges_are_limited_and_deduplicated():
    cands = [cand(x) for x in "abcde"]
    rng = np.random.default_rng(0)
    m = rng.random((5, 5)); m = (m + m.T) / 2; np.fill_diagonal(m, 1.0)
    g = build_graph(cands, m, neighbours_per_candidate=1)
    cc = [e for e in g["edges"] if e["source"] != "input"]
    pairs = {frozenset((e["source"], e["target"])) for e in cc}
    assert len(pairs) == len(cc)
    assert len(cc) <= 5
    assert all(e["source"] != e["target"] for e in cc)


def test_candidate_edge_picks_the_most_similar_neighbour():
    cands = [cand("a"), cand("b"), cand("c")]
    m = np.array([[1, .9, .1], [.9, 1, .2], [.1, .2, 1]])
    g = build_graph(cands, m, neighbours_per_candidate=1)
    pairs = {frozenset((e["source"], e["target"])): e["weight"]
             for e in g["edges"] if e["source"] != "input"}
    assert pairs[frozenset("ab")] == pytest.approx(0.9)
    assert frozenset("ac") not in pairs


def test_duplicate_and_reserved_ids_are_dropped_and_matrix_stays_aligned():
    cands = [cand("a"), cand("a"), cand("input"), cand("b")]
    m = np.eye(4); m[0, 3] = m[3, 0] = 0.6
    g = build_graph(cands, m, neighbours_per_candidate=1)
    assert [n["id"] for n in g["nodes"]] == ["input", "a", "b"]
    ab = [e for e in g["edges"] if e["source"] == "a" and e["target"] == "b"]
    assert ab and ab[0]["weight"] == pytest.approx(0.6)


def test_labels_are_truncated_and_style_cluster_falls_back_to_medium():
    g = build_graph([cand("a", prompt="x" * 100, style="Cyberpunk"), cand("b", medium="Oil Painting"), cand("c")])
    assert len(g["nodes"][1]["label"]) <= 40 and g["nodes"][1]["label"].endswith("…")
    assert g["nodes"][1]["style_cluster"] == "cyberpunk"
    assert g["nodes"][2]["style_cluster"] == "oil painting"
    assert g["nodes"][3]["style_cluster"] is None


def test_weights_are_clamped_and_empty_input_gives_just_the_input_node():
    g = build_graph([cand("a", sim=1.0)], None)
    assert 0 <= g["edges"][0]["weight"] <= 1
    assert build_graph([]) == {"nodes": g["nodes"][:1], "edges": []}

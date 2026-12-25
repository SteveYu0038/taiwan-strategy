"""分級試跑工具的基本檢查：可重現、數值在範圍內、衝擊會沿著邊的方向傳導。"""
import json

import numpy as np

from reference.refmodel.qualrun import Catalog, Universe, run, shock_test


def make_catalog(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    variables = [
        {"id": "v_a", "name": "世界價格", "scope": "world", "kind": "aux", "tier": "fast"},
        {"id": "v_b", "name": "國內成本", "scope": "country", "kind": "aux", "tier": "fast"},
        {"id": "v_c", "name": "庫存", "scope": "country", "kind": "stock", "tier": "mid"},
        {"id": "v_d", "name": "雙邊緊張", "scope": "pair", "pair_direction": "symmetric", "kind": "stock", "tier": "mid"},
        {"id": "v_e", "name": "轉嫁政策", "scope": "country", "kind": "policy", "tier": "fast"},
    ]
    end = lambda var, who="self": {"var": var, "component": None, "who": who}
    base = {"role": "direct", "moderates": None, "strength_class": "strong", "delay_class": "same_quarter",
            "shape_type": None, "threshold_side": None, "agg": None, "transfer": False, "evidence": "B", "dispute": "low"}
    edges = [
        {**base, "id": "g1", "path_id": "r1", "step": 1, "from": end("v_a"), "to": end("v_b"), "sign": "+"},
        {**base, "id": "g2", "path_id": "r1", "step": 2, "from": end("v_b"), "to": end("v_c"), "sign": "-"},
        {**base, "id": "g3", "path_id": "r1", "step": 3, "from": end("v_e"), "to": None, "sign": "+",
         "role": "moderator", "moderates": "g1"},
        {**base, "id": "g4", "path_id": "r2", "step": 1, "from": end("v_d", "pair"), "to": end("v_c"), "sign": "+",
         "agg": "max", "delay_class": "quarters"},
    ]
    (model / "variables.json").write_text(json.dumps(variables, ensure_ascii=False), encoding="utf-8")
    (model / "edges.json").write_text(json.dumps(edges, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_same_seed_repeats_and_values_stay_in_range(tmp_path):
    root = make_catalog(tmp_path)
    report = run(root, countries=4, quarters=12, universes=5, seed=3)
    assert report["repeatable_with_same_seed"] is True
    assert report["distinct_universes"] == 5
    uni = Universe(Catalog(root), 4, 3)
    for _ in range(12):
        uni.step()
    snap = uni.snapshot()
    assert np.all((snap >= 0) & (snap <= 1))


def test_shock_follows_edge_signs(tmp_path):
    root = make_catalog(tmp_path)
    report = shock_test(root, countries=4, quarters=12, universes=5, seed=3,
                        vid="v_a", value=0.95, start=2, duration=4)
    by_id = {r["id"]: r for r in report["responses"]}
    assert by_id["v_b"]["share_up"] == 1.0   # 價格上升，成本跟著上升
    assert by_id["v_c"]["share_up"] == 0.0   # 成本上升，庫存下降
    assert "v_d" not in by_id                # 沒有邊通往雙邊緊張，不應有反應

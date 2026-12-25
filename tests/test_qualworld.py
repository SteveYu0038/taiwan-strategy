"""決策與事件試跑的基本檢查：可重現、各國會把槓桿往對目標有利的方向推、事件會留下紀錄。"""
import json

import numpy as np

from reference.refmodel.qualrun import Catalog
from reference.refmodel.qualworld import World, factory
from reference.refmodel.qualrun import run


def make_catalog(tmp_path, sign="+"):
    model = tmp_path / "model"
    model.mkdir(parents=True)
    variables = [
        {"id": "v_politics_05", "name": "執政支持度", "scope": "country", "kind": "stock", "tier": "fast"},
        {"id": "vc_lever", "name": "補貼", "scope": "country", "kind": "policy", "tier": "fast"},
        {"id": "v_trade_04", "name": "准入條件", "scope": "country", "kind": "stock", "tier": "slow"},
    ]
    end = lambda var: {"var": var, "component": None, "who": "self"}
    edges = [{"id": "g1", "path_id": "r1", "step": 1, "from": end("vc_lever"), "to": end("v_politics_05"), "sign": sign,
              "role": "direct", "moderates": None, "strength_class": "strong", "delay_class": "same_quarter",
              "shape_type": None, "threshold_side": None, "agg": None, "transfer": False, "evidence": "B", "dispute": "low"}]
    (model / "variables.json").write_text(json.dumps(variables, ensure_ascii=False), encoding="utf-8")
    (model / "edges.json").write_text(json.dumps(edges, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def lever_shift(root, sign_dir):
    shifts = []
    for seed in range(8):
        w = World(Catalog(root), 4, seed, decisions=True, events=False)
        for _ in range(8):
            w.step()
        shifts.append(float((w.stance["vc_lever"] - w.x0["vc_lever"]).mean()))
    return np.mean(shifts)


def test_countries_push_levers_toward_their_goals(tmp_path):
    up = lever_shift(make_catalog(tmp_path / "up", "+"), 1)
    down = lever_shift(make_catalog(tmp_path / "down", "-"), -1)
    assert up > 0.02      # 槓桿對支持度有利：往上推
    assert down < -0.02   # 槓桿對支持度不利：往下收


def test_repeatable_and_events_are_recorded(tmp_path):
    root = make_catalog(tmp_path / "c")
    report = run(root, countries=4, quarters=16, universes=4, seed=5, make=factory(True, True))
    assert report["repeatable_with_same_seed"] is True
    fired = 0
    for seed in range(20):
        w = World(Catalog(root), 4, seed, decisions=False, events=True)
        for _ in range(16):
            w.step()
        fired += w.event_count["p_03"]   # 設定檔中「法源被推翻」對應准入條件
        assert np.all((w.snapshot() >= 0) & (w.snapshot() <= 1))
    assert fired > 0

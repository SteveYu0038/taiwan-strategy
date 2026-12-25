"""參考模型的測試。使用示意資料包，檢查的是機制，不是數值設定。"""

import copy
from pathlib import Path

import numpy as np
import pytest

from refmodel import Config, Engine, PackError, compile_pack, explain, load_pack, pack_from_dict, validate
from refmodel import rng
from refmodel.demo import demo_pack_dict

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return compile_pack(pack_from_dict(demo_pack_dict()))


def run(model, seed=7, quarters=16, player=None, config=None, scenario=None, **kw):
    eng = Engine(model, config)
    st = eng.init_state([seed], scenario)
    return eng, st, eng.run(st, quarters, player=player, **kw)


# ---------------------------------------------------------------- 資料包檢查
def test_demo_pack_on_disk_matches_builder():
    """world/demo 的 JSON 與產生它的程式一致，且通過檢查。"""
    assert load_pack(ROOT / "world" / "demo").data == demo_pack_dict()


def errors(data):
    return {i.rule for i in validate(data) if i.level == "error"}


def test_rejects_algebraic_loop():
    d = demo_pack_dict()
    d["relations"].append(dict(d["relations"][10], id="r_loop", **{"from": "politics.support"},
                               to="energy.power_margin"))
    assert "代數迴圈" in errors(d)
    with pytest.raises(PackError):
        pack_from_dict(d)


def test_loop_through_delay_is_allowed():
    d = demo_pack_dict()
    d["relations"].append(dict(d["relations"][10], id="r_loop", **{"from": "politics.support"},
                               to="energy.power_margin", delay=dict(type="first_order", quarters=2)))
    assert "代數迴圈" not in errors(d)


def test_rejects_missing_source_without_grade_d():
    d = demo_pack_dict()
    d["variables"][0]["evidence"] = "A"
    assert "來源" in errors(d)


def test_rejects_isolated_stock():
    d = demo_pack_dict()
    d["variables"].append(dict(d["variables"][0], id="world.orphan", decay=0.0))
    assert "孤立存量" in errors(d)


def test_rejects_policy_domain_with_fewer_than_three_routes():
    d = demo_pack_dict()
    d["variables"] = [v for v in d["variables"] if v["id"] != "energy.policy_nuclear"]
    d["relations"] = [r for r in d["relations"] if r["from"] != "energy.policy_nuclear"]
    assert "多面性" in errors(d)


def test_rejects_unknown_reference_and_bad_format():
    d = demo_pack_dict()
    d["relations"][0]["to"] = "no.such"
    assert "參照" in errors(d)
    d = demo_pack_dict()
    d["relations"][0]["sign"] = "?"
    assert "格式" in errors(d)


def test_warns_on_hidden_assumption_without_signal():
    d = demo_pack_dict()
    del d["assumptions"][0]["signals"]
    assert any(i.rule == "訊號" and i.level == "warning" for i in validate(d))


# ---------------------------------------------------------------- 展開
def test_high_detail_variables_only_exist_for_high_detail_countries(model):
    assert ("society.mobilization", 0) in model.index
    assert ("society.mobilization", 2) not in model.index


def test_every_country_shares_the_same_core_structure(model):
    core = {v["id"] for v in model.pack.variables if v["scope"] == "country" and v.get("detail", "core") == "core"}
    for c in range(len(model.countries)):
        assert core <= {vid for (vid, cc) in model.index if cc == c}


# ---------------------------------------------------------------- 亂數與重播
def test_rng_is_a_pure_function_of_its_key():
    seed = np.array([1, 2], dtype=np.uint64)
    a = rng.uniform(seed, 3, 5, 10)
    assert np.array_equal(a, rng.uniform(seed, 3, 5, 10))
    assert np.array_equal(a[:, 4:], rng.uniform(seed, 3, 5, 6, offset=4))
    assert not np.array_equal(a, rng.uniform(seed, 3, 6, 10))
    assert not np.array_equal(a[0], a[1])


def test_rng_distribution_is_sane():
    u = rng.uniform(np.array([9], dtype=np.uint64), 1, 0, 200_000)[0]
    assert 0 <= u.min() and u.max() < 1 and abs(u.mean() - 0.5) < 0.005
    z = rng.normal(np.array([9], dtype=np.uint64), 4, 5, 0, 200_000)[0]
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01


def test_same_seed_replays_exactly(model):
    assert run(model, 11)[2].digest() == run(model, 11)[2].digest()
    assert run(model, 11)[2].digest() != run(model, 12)[2].digest()


def test_batched_run_equals_single_runs(model):
    eng = Engine(model)
    batch = eng.run(eng.init_state([3, 4, 5]), 8).hist
    for k, seed in enumerate([3, 4, 5]):
        np.testing.assert_allclose(batch[:, k], run(model, seed, 8)[2].hist[:, 0], rtol=0, atol=1e-12)


def test_values_stay_finite_and_in_range(model):
    eng = Engine(model)
    hist = eng.run(eng.init_state(np.arange(50)), 32).hist
    assert np.isfinite(hist).all()
    assert (hist >= model.vmin - 1e-9).all() and (hist <= model.vmax + 1e-9).all()


def test_player_decision_does_not_change_event_dice(model):
    """玩家改變決策後重跑，事件的骰子不變，才能做反事實比較。"""
    cfg = Config(lookahead=0, attention=0)
    _, _, a = run(model, 5, 8, config=cfg)
    _, _, b = run(model, 5, 8, config=cfg, player={0: [("energy.policy_reserve", 3)]})
    i = model.var("world.climate_stress")
    np.testing.assert_array_equal(a.hist[:, 0, i], b.hist[:, 0, i])
    assert not np.array_equal(a.hist[:, 0, model.var("energy.fuel_stock", "A")],
                              b.hist[:, 0, model.var("energy.fuel_stock", "A")])


# ---------------------------------------------------------------- 速度層與延遲
def test_slow_tier_only_moves_every_fourth_quarter(model):
    _, _, res = run(model, 2, 12)
    x = res.hist[:, 0, model.var("world.climate_stress")]
    moved = np.nonzero(np.diff(x))[0]
    assert len(moved) and set(moved % 4) == {0}


def test_delay_makes_effect_arrive_late(model):
    cfg = Config(lookahead=0, attention=0)
    eng = Engine(model, cfg)
    base = eng.init_state([1])
    gas, nuclear = base.copy(), base.copy()
    eng.step(gas, [("energy.policy_gas", 5)], events=False, noise=False)
    eng.step(nuclear, [("energy.policy_nuclear", 5)], events=False, noise=False)
    eng.step(base, events=False, noise=False)
    i = model.var("energy.power_margin", "A")
    gain_gas, gain_nuclear = gas.X[0, i] - base.X[0, i], nuclear.X[0, i] - base.X[0, i]
    assert gain_gas > gain_nuclear > 0  # 兩季延遲的比八季延遲的先見效


# ---------------------------------------------------------------- 反應形狀
def shape_response(shape, params, inputs, quarters_each=1):
    """建一個只有一條關係的小模型，餵入一串輸入值，回傳輸出。"""
    d = demo_pack_dict()
    d["variables"] = [
        dict(id="t.x", name="x", subsystem="t", kind="policy", unit="指數", min=0, max=2, init=1, ref=1, tier="fast",
             scope="country", evidence="D", domain="t", route="executive", step=0.01),
        dict(id="t.p2", name="p2", subsystem="t", kind="policy", unit="指數", min=0, max=1, init=0, tier="fast",
             scope="country", evidence="D", domain="t", route="executive", step=0.1),
        dict(id="t.p3", name="p3", subsystem="t", kind="policy", unit="指數", min=0, max=1, init=0, tier="fast",
             scope="country", evidence="D", domain="t", route="executive", step=0.1),
        dict(id="t.y", name="y", subsystem="t", kind="aux", unit="指數", min=-1, max=39, init=0, tier="fast",
             scope="country", evidence="D"),
    ]
    d["relations"] = [dict(id="r", **{"from": "t.x"}, to="t.y", sign="+", combine="add", gain=1.0,
                           shape=dict(type=shape, params=params), delay=dict(type="none"), evidence="D",
                           dispute="low", source=[], explain="測試")]
    d["manifest"] = dict(pack_version="t", schema_version="S0.1", date="2026-12-25", changes=[], subsystems=["t"])
    d["actors"] = [dict(id="A", name="甲", detail="high", control="player", goals={})]
    d["flows"], d["events"], d["assumptions"] = [], [], []
    d["scenarios"] = [dict(id="s", name="s", basis="測試", init={})]
    m = compile_pack(pack_from_dict(d))
    eng = Engine(m)
    st = eng.init_state([0])
    ix, iy = m.var("t.x", "A"), m.var("t.y", "A")
    out = []
    for u in inputs:
        st.X[0, ix] = 1 + 2 * u  # 讓正規化後的輸入等於 u
        for _ in range(quarters_each):
            eng.step(st, events=False, noise=False)
        out.append(st.X[0, iy] / 40)  # 還原成正規化的效果
    return np.array(out)


def test_diminishing_returns_flatten():
    y = shape_response("diminishing", None, [0.1, 0.2, 0.3, 0.4])
    assert (np.diff(y) > 0).all() and (np.diff(y, 2) < 0).all()


def test_increasing_returns_accelerate_and_are_capped():
    y = shape_response("increasing", dict(k=4, cap=0.5), [0.05, 0.1, 0.15, 0.2, 0.5])
    assert (np.diff(y[:4], 2) > 0).all() and y[-1] == pytest.approx(0.5)


def test_threshold_is_flat_then_jumps():
    y = shape_response("threshold", dict(theta=0.3, steep=40), [0.0, 0.1, 0.2, 0.4, 0.5])
    assert abs(y[2] - y[0]) < 0.05 and y[3] - y[2] > 0.8


def test_hysteresis_does_not_return_on_the_same_path():
    y = shape_response("hysteresis", dict(up=0.3, down=0.1), [0.0, 0.2, 0.4, 0.2, 0.05])
    assert list(np.round(y)) == [0, 0, 1, 1, 0]  # 0.2 去程時關、回程時開


def test_depreciating_leverage_wears_out_and_recovers():
    used = shape_response("depreciating", dict(half=0.5, recover=0.5), [0.4] * 6)
    assert (np.diff(used) < 0).all()  # 連續使用，效果一季比一季差
    rested = shape_response("depreciating", dict(half=0.5, recover=0.5), [0.4] * 6 + [0.0] * 12 + [0.4])
    assert rested[-1] > used[-1]  # 停用一段時間後回復


# ---------------------------------------------------------------- 條件、調節、體制、網路
def test_conditional_relation_only_acts_when_condition_holds(model):
    cfg = Config(lookahead=0, attention=0)
    calm = Engine(model, cfg).init_state([1], "s_base")
    tense = Engine(model, cfg).init_state([1], "s_tense")
    edge = [k for k in range(model.n_edge) if model.pack.relations[model.e_tmpl[k]]["id"] == "r_ally_safety"]
    assert edge
    for st, expect in ((calm, False), (tense, True)):
        contrib = np.zeros((1, model.n_edge))
        st.X[0, model.var("security.arms", "C")] = 0.9
        Engine(model, cfg).step(st, events=False, noise=False, contrib=contrib)
        assert bool(np.abs(contrib[0, edge]).sum() > 0) is expect


def test_regime_switch_changes_gain(model):
    """進入危機體制後，同一條關係的增益放大。"""
    eng = Engine(model, Config(lookahead=0, attention=0))
    assert model.regime_names[eng.init_state([1]).regime[0]] == "peace"
    st = eng.init_state([1], "s_tense")
    assert model.regime_names[st.regime[0]] == "crisis"
    forced = st.copy()
    forced.regime[:] = 0  # 同樣的狀態，但強制當成平時
    eng._aux_pass(st, 0.0, None)
    eng._aux_pass(forced, 0.0, None)
    i = model.var("world.fuel_price")
    assert st.X[0, i] > forced.X[0, i]


def test_regime_has_hysteresis(model):
    eng = Engine(model, Config(lookahead=0, attention=0))
    st = eng.init_state([1])
    i = model.regime_inst
    seen = []
    for x in (0.45, 0.55, 0.45, 0.35):
        st.X[0, i] = x
        eng._update_regime(st)
        seen.append(model.regime_names[st.regime[0]])
    assert seen == ["peace", "crisis", "crisis", "peace"]


def test_shock_cascades_along_the_network(model):
    eng = Engine(model, Config(lookahead=0, attention=0))
    st = eng.init_state([1])
    a, b, c = (model.var("energy.supply_shock", k) for k in "ABC")
    delta = np.zeros((1, model.n_var))
    delta[0, a] = 1.0
    eng._cascade(st, delta)
    assert st.S[0, b] == pytest.approx(0.5 * 0.4)  # 甲到乙的依賴度 0.4
    assert st.S[0, c] == pytest.approx(0.5 * 0.2 + 0.5 * 0.5 * 0.4 * 0.3)  # 直接一段，加上經乙轉手的一段
    assert st.S[0, a] == 0  # 沒有流向甲的能源


# ---------------------------------------------------------------- 事件
def test_events_are_heavy_tailed_and_state_dependent(model):
    eng = Engine(model, Config(lookahead=0, attention=0))
    i = model.var("energy.supply_shock", "A")

    def sizes(scenario):
        st = eng.init_state(np.arange(4000), scenario)
        eng._events(st, None)
        return st.S[:, i]

    calm, tense = sizes("s_base"), sizes("s_tense")
    assert (tense > 0).sum() > 1.5 * (calm > 0).sum()  # 緊張時發生率較高
    hit = tense[tense > 0]
    assert hit.max() > 4 * np.median(hit)  # 厚尾：最大的遠大於一般的


def test_warning_delays_the_event_by_one_quarter(model):
    d = demo_pack_dict()
    d["events"][1]["base_rate"] = 50.0  # 一定發生
    m = compile_pack(pack_from_dict(d))
    eng = Engine(m, Config(lookahead=0, attention=0))
    st = eng.init_state([1])
    log0, log1 = {}, {}
    eng.step(st, log=log0)
    eng.step(st, log=log1)
    assert not any(name == "e_border_clash" for name, _ in log0["事件"])
    assert ("e_border_clash", 1) in log0["預警"]
    assert any(name == "e_border_clash" for name, _ in log1["事件"])


def test_pressure_in_one_subsystem_raises_rates_in_another(model):
    eng = Engine(model, Config(lookahead=0, attention=0))
    n = 20000
    quiet, stressed = eng.init_state(np.arange(n)), eng.init_state(np.arange(n))
    stressed.pressure[:, model.subsystems.index("security")] = 2.0
    i = model.var("energy.supply_shock", "A")
    eng._events(quiet, None)
    eng._events(stressed, None)
    assert (stressed.S[:, i] > 0).sum() > 1.5 * (quiet.S[:, i] > 0).sum()


# ---------------------------------------------------------------- 世界假設、判斷、類玩家
def test_assumptions_are_drawn_once_per_game_within_range(model):
    eng = Engine(model)
    st = eng.init_state(np.arange(500))
    a = st.assum[:, 1:]
    assert (a >= model.as_lo).all() and (a <= model.as_hi).all() and a.std(axis=0).min() > 0.05
    before = a.copy()
    eng.run(st, 4)
    np.testing.assert_array_equal(before, st.assum[:, 1:])


def test_hidden_assumption_starts_unknown_and_belief_converges(model):
    eng = Engine(model, Config(lookahead=0, attention=0))
    st = eng.init_state(np.arange(300))
    hidden = np.nonzero(~model.as_public)[0][0] + 1
    public = np.nonzero(model.as_public)[0][0] + 1
    np.testing.assert_array_equal(st.belief[:, :, public], np.repeat(st.assum[:, None, public], 3, 1))
    err0 = np.abs(st.belief[:, 1, hidden] - st.assum[:, hidden]).mean()
    eng.run(st, 12)
    err1 = np.abs(st.belief[:, 1, hidden] - st.assum[:, hidden]).mean()
    assert err0 > 0.15 and err1 < 0.5 * err0


def test_system_countries_act_and_player_country_does_not(model):
    _, _, res = run(model, 3, 4)
    who = {name.split("@")[1] for lg in res.logs for _, name, _, _ in lg.get("行動", [])}
    assert who and "A" not in who


def test_arms_race_emerges_from_mutual_reaction(model):
    """乙、丙兩國各自追求安全感，結果互相加碼：策略互動造成的螺旋。"""
    _, _, res = run(model, 3, 12)
    b, c = model.var("security.arms", "B"), model.var("security.arms", "C")
    assert res.hist[-1, 0, b] > res.hist[0, 0, b] + 0.2 and res.hist[-1, 0, c] > res.hist[0, 0, c] + 0.2
    assert res.hist[-1, 0, model.var("security.threat", "A")] > res.hist[0, 0, model.var("security.threat", "A")]


def test_institutions_can_block_or_amend(model):
    eng = Engine(model)
    st = eng.init_state(np.arange(2000))
    i = model.var("energy.policy_nuclear", "A")
    eng._apply(st, eng._player_actions(st, [("energy.policy_nuclear", 1)]), None, "玩家")
    step = np.round((st.X[:, i] - 0.3) / 0.1, 6)
    assert set(np.unique(step)) == {0.0, 0.5, 1.0}  # 卡關、修正、通過三種結果都出現


def test_sync_decisions_changes_outcomes_only_through_events(model):
    """系統國家改為與玩家同步決定時，差別來自決策前是否已看到當季事件。"""
    seeds = np.arange(30)

    def hist(sync, events):
        eng = Engine(model, Config(sync_decisions=sync))
        st = eng.init_state(seeds, "s_tense")
        out = [st.X.copy()]
        for _ in range(8):
            eng.step(st, events=events)
            out.append(st.X.copy())
        return np.stack(out)

    assert not np.array_equal(hist(True, True), hist(False, True))
    np.testing.assert_array_equal(hist(True, False), hist(False, False))


def test_learning_weights_move_with_experience(model):
    eng, st, _ = run(model, 3, 8)
    assert not np.allclose(st.conf, 1.0)
    assert (st.conf >= 0).all() and (st.conf <= 2).all()


# ---------------------------------------------------------------- 前瞻預估與歸因
def test_forecast_paths_share_the_present_but_not_the_future(model):
    eng = Engine(model)
    st = eng.init_state([8])
    eng.run(st, 2)
    paths = eng.forecast(st, 40, 6)
    assert paths.shape == (7, 40, model.n_var)
    np.testing.assert_array_equal(paths[0], np.repeat(st.X, 40, 0))
    assert paths[-1, :, model.var("industry.output", "A")].std() > 0
    assert st.t == 2  # 預估不會改動本局


def test_attribution_names_the_relations_behind_a_change(model):
    _, _, res = run(model, 3, 6, attribution=True)
    top = explain(model, res.attribution[-1], model.var("politics.support", "A"))
    assert {t[0] for t in top} == {"r_margin_support", "r_trust_support"}
    assert all(np.isfinite(t[2]) for t in top)

"""示意資料包。

用途只有一個：讓參考模型的每一種機制都有東西可以算、可以測。
裡面的國家是虛構的甲、乙、丙三國，所有變數、數值與關係都是為了測試而編的，
不是遊戲設定，也不代表任何真實國家。真正的內容由世界系統模型提供。
"""

from __future__ import annotations


def _var(id, name, kind, lo, hi, init, tier="fast", scope="country", unit="指數", **kw):
    return dict(id=id, name=name, subsystem=id.split(".")[0], kind=kind, unit=unit, min=lo, max=hi, init=init,
                tier=tier, scope=scope, evidence="D", **kw)


def _rel(id, src, dst, sign, gain, explain, shape="linear", params=None, combine="add", delay=0, dispute="low",
         **kw):
    return dict(id=id, **{"from": src}, to=dst, sign=sign, combine=combine, gain=gain,
                shape=dict(type=shape, params=params),
                delay=dict(type="first_order", quarters=delay) if delay else dict(type="none"),
                evidence="D", dispute=dispute, source=[], explain=explain, **kw)


def demo_pack_dict() -> dict:
    variables = [
        _var("world.tension", "國際緊張程度", "stock", 0, 1, 0.3, tier="mid", scope="world", decay=0.1),
        _var("world.fuel_price", "燃料價格", "aux", 0, 200, 60, scope="world", unit="元"),
        _var("world.climate_stress", "氣候壓力", "exog", 0, 1, 0.2, tier="slow", scope="world", trend=0.002,
             noise=0.01),
        _var("energy.fuel_stock", "燃料安全存量", "stock", 0, 60, 30, unit="天", decay=0.2),
        _var("energy.supply_shock", "供應衝擊", "aux", 0, 1, 0),
        _var("energy.power_margin", "備轉容量率", "aux", 0, 30, 12, unit="百分比"),
        _var("energy.policy_reserve", "提高安全存量", "policy", 0, 1, 0.3, domain="energy", route="budget",
             step=0.1),
        _var("energy.policy_gas", "擴建燃氣", "policy", 0, 1, 0.3, domain="energy", route="executive", step=0.1),
        _var("energy.policy_nuclear", "核能延役", "policy", 0, 1, 0.3, domain="energy", route="law", step=0.1),
        _var("industry.output", "產業產出", "stock", 0, 200, 100, tier="mid", decay=0.1),
        _var("industry.offshoring", "產業外移", "aux", 0, 1, 0),
        _var("society.trust", "社會信任", "stock", 0, 1, 0.5, tier="mid", decay=0.05),
        _var("society.mobilization", "社會動員", "aux", 0, 1, 0.2, detail="high"),
        _var("politics.support", "施政支持", "aux", 0, 1, 0.5),
        _var("security.arms", "軍事能力", "stock", 0, 1, 0.3, tier="mid", decay=0.05),
        _var("security.threat", "感受到的威脅", "aux", 0, 1, 0.3),
        _var("security.safety", "安全感", "aux", 0, 1, 0.5),
        _var("security.policy_arms", "增加軍備", "policy", 0, 1, 0.3, domain="security", route="budget", step=0.1),
        _var("security.policy_dialogue", "對話降溫", "policy", 0, 1, 0.3, domain="security", route="executive",
             step=0.1),
        _var("security.policy_sanction", "經濟施壓", "policy", 0, 1, 0.0, domain="security", route="executive",
             step=0.1),
    ]
    relations = [
        _rel("r_price_stock", "world.fuel_price", "energy.fuel_stock", "-", 0.3, "燃料變貴，各國補庫存變慢",
             shape="threshold", params=dict(theta=0.1, steep=20), link="broadcast"),
        _rel("r_reserve_stock", "energy.policy_reserve", "energy.fuel_stock", "+", 0.4, "提高安全存量的政策",
             shape="diminishing"),
        _rel("r_stock_margin", "energy.fuel_stock", "energy.power_margin", "-", 0.5, "存量跌破門檻後，供電吃緊",
             shape="threshold", params=dict(theta=-0.2, steep=20, below=True)),
        _rel("r_gas_margin", "energy.policy_gas", "energy.power_margin", "+", 0.3, "擴建燃氣，兩季後見效",
             shape="diminishing", delay=2),
        _rel("r_nuclear_margin", "energy.policy_nuclear", "energy.power_margin", "+", 0.4, "核能延役，八季後見效",
             delay=8),
        _rel("r_shock_margin", "energy.supply_shock", "energy.power_margin", "-", 0.8, "供應衝擊壓低備轉容量；存量低時影響放大",
             moderator=dict(var="energy.fuel_stock", gain=-1.5)),
        _rel("r_margin_output", "energy.power_margin", "industry.output", "+", 0.2, "供電穩定，產業擴張"),
        _rel("r_price_offshore", "world.fuel_price", "industry.offshoring", "+", 1.0, "燃料太貴時產業外移，價格回落也不馬上回來",
             shape="hysteresis", params=dict(up=0.15, down=0.05), link="broadcast"),
        _rel("r_offshore_output", "industry.offshoring", "industry.output", "-", 0.15, "外移使產出下降"),
        _rel("r_output_trust", "industry.output", "society.trust", "+", 0.1, "景氣好，信任慢慢累積", delay=2),
        _rel("r_trust_mobil", "society.trust", "society.mobilization", "-", 0.6, "信任低時動員升高"),
        _rel("r_margin_support", "energy.power_margin", "politics.support", "+", 0.3, "不缺電，支持上升"),
        _rel("r_trust_support", "society.trust", "politics.support", "+", 0.5, "信任帶動支持"),
        _rel("r_policy_arms", "security.policy_arms", "security.arms", "+", 0.3, "增加軍備", shape="diminishing"),
        _rel("r_arms_threat", "security.arms", "security.threat", "+", 0.8, "他國的軍備被自己看成威脅",
             link="network", network="security", dispute="high"),
        _rel("r_arms_safety", "security.arms", "security.safety", "+", 0.5, "自己的軍備提高安全感"),
        _rel("r_threat_safety", "security.threat", "security.safety", "-", 0.6, "威脅降低安全感"),
        _rel("r_ally_safety", "security.arms", "security.safety", "+", 0.3, "盟友的軍備只在危機時算數",
             link="network", network="alliance", condition=dict(var="world.tension", op=">", value=0.5)),
        _rel("r_threat_tension", "security.threat", "world.tension", "+", 0.3, "各國的威脅感推高國際緊張",
             link="aggregate"),
        _rel("r_dialogue_tension", "security.policy_dialogue", "world.tension", "-", 0.2, "對話降低緊張",
             link="aggregate"),
        _rel("r_sanction_output", "security.policy_sanction", "industry.output", "-", 0.3, "經濟施壓傷害對方產出，越常用越沒效",
             shape="depreciating", params=dict(half=0.5, recover=0.1), link="network", network="trade"),
        _rel("r_tension_price", "world.tension", "world.fuel_price", "+", 0.5, "緊張推高燃料價格，危機時更劇烈",
             shape="increasing", combine="multiply", regime=dict(crisis=1.5, conflict=2.5), dispute="high"),
        _rel("r_climate_price", "world.climate_stress", "world.fuel_price", "+", 0.2, "氣候壓力推高燃料價格"),
        _rel("r_shock_cascade", "energy.supply_shock", "energy.supply_shock", "+", 0.5, "供應衝擊沿能源流動傳給下游",
             link="cascade", network="energy", rounds=2),
    ]
    actor = dict(goals={"politics.support": 1.0, "security.safety": 0.8, "industry.output": 0.5},
                 obs_noise=0.05, belief_rate=0.3, learn_rate=0.1)
    actors = [
        dict(id="A", name="甲國", detail="high", control="player", **actor),
        dict(id="B", name="乙國", detail="high", control="system", **actor),
        dict(id="C", name="丙國", detail="low", control="system", **actor),
    ]

    def flow(kind, a, b, dep):
        return dict(kind=kind, **{"from": a}, to=b, dependence=dep)

    flows = [
        flow("energy", "A", "B", 0.4), flow("energy", "A", "C", 0.2), flow("energy", "B", "C", 0.3),
        flow("security", "A", "B", 0.5), flow("security", "B", "A", 0.5), flow("security", "B", "C", 0.3),
        flow("security", "C", "B", 0.3), flow("security", "A", "C", 0.2), flow("security", "C", "A", 0.2),
        flow("trade", "A", "B", 0.3), flow("trade", "B", "A", 0.3), flow("trade", "B", "C", 0.3),
        flow("trade", "C", "B", 0.3), flow("trade", "A", "C", 0.3), flow("trade", "C", "A", 0.3),
        flow("alliance", "A", "C", 0.5), flow("alliance", "C", "A", 0.5),
    ]
    pareto = dict(dist="pareto", alpha=1.8, xmin=0.1, cap=1.0)
    events = [
        dict(id="e_route_blocked", name="航道受阻", subsystem="energy", scope="country", base_rate=0.04,
             drivers=[dict(var="world.tension", gain=3.0)], coupling=[dict(subsystem="security", gain=0.5)],
             scale=pareto, effects=[dict(var="energy.supply_shock", gain=1.0)], warning=0, evidence="D"),
        dict(id="e_border_clash", name="邊境衝突", subsystem="security", scope="world", base_rate=0.03,
             drivers=[dict(var="world.tension", gain=4.0)], coupling=[dict(subsystem="energy", gain=0.3)],
             scale=pareto, effects=[dict(var="world.tension", gain=0.5)], warning=1, evidence="D"),
        dict(id="e_disaster", name="天災", subsystem="world", scope="country", base_rate=0.03,
             drivers=[dict(var="world.climate_stress", gain=2.0)], scale=pareto,
             effects=[dict(var="industry.output", gain=-0.3), dict(var="energy.fuel_stock", gain=-0.3)],
             warning=0, evidence="D"),
    ]
    assumptions = [
        dict(id="a_intent", name="軍備有多容易被看成威脅", target=dict(type="relation", id="r_arms_threat"),
             range=[0.5, 1.5], draw="uniform", public=False, signals=["security.threat"], basis="示意"),
        dict(id="a_disaster", name="天災頻率", target=dict(type="event", id="e_disaster"),
             range=[0.5, 2.0], draw="uniform", public=True, basis="示意"),
        dict(id="a_price", name="緊張對價格的影響", target=dict(type="relation", id="r_tension_price"),
             range=[0.6, 1.4], draw="uniform", public=True, basis="示意"),
    ]
    scenarios = [
        dict(id="s_base", name="平穩開局", basis="示意", init={}),
        dict(id="s_tense", name="高張力開局", basis="示意", init={"world.tension": 0.55}, estimated=["world.tension"]),
        dict(id="s_short", name="丙國缺料開局", basis="示意", init={"energy.fuel_stock@C": 10}),
    ]
    manifest = dict(
        pack_version="W0.0-demo", schema_version="S0.1", date="2026-12-25",
        changes=["示意資料包，只供測試參考模型使用"],
        note="國家、變數、數值與關係都是虛構的測試資料，不是遊戲設定。",
        subsystems=["world", "energy", "industry", "society", "politics", "security"],
        regime=dict(var="world.tension", levels=[dict(name="peace"), dict(name="crisis", enter=0.5, exit=0.4),
                                                 dict(name="conflict", enter=0.8, exit=0.7)]),
        institutions=dict(support_var="politics.support", routes=dict(
            executive=dict(base=1.0), budget=dict(base=0.7, slope=0.6, amend=0.15),
            law=dict(base=0.4, slope=0.8, amend=0.2))),
    )
    return dict(manifest=manifest, variables=variables, relations=relations, actors=actors, flows=flows,
                events=events, assumptions=assumptions, scenarios=scenarios, sources=[])

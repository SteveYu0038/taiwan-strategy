"""產生指定規模的合成資料包，只用來量測運算時間。

內容是隨機產生的，沒有任何意義；用途是回答「模型長到這個規模時算得動嗎」。
"""

from __future__ import annotations

import random

SHAPES = [("linear", 40), ("diminishing", 20), ("threshold", 15), ("increasing", 5), ("depreciating", 10),
          ("hysteresis", 10)]
KINDS = ["energy", "chips", "trade", "security", "information", "food"]
ROUTES = ["executive", "budget", "law"]


def synth_pack(countries: int = 10, subsystems: int = 14, world_subsystems: int = 4, per_subsystem: int = 20,
               relation_ratio: float = 2.5, events: int = 10, assumptions: int = 12, seed: int = 1) -> dict:
    r = random.Random(seed)
    subs = [f"s{k:02d}" for k in range(subsystems)]
    wsubs = [f"w{k:02d}" for k in range(world_subsystems)]
    variables, order = [], {}

    def add(vid, sub, kind, scope, tier, **kw):
        order[vid] = len(variables)
        variables.append(dict(id=vid, name=vid, subsystem=sub, kind=kind, unit="指數", min=0.0, max=1.0, init=0.5,
                              tier=tier, scope=scope, evidence="D", **kw))

    for si, sub in enumerate(subs + wsubs):
        scope = "country" if si < subsystems else "world"
        tier = "slow" if si % 7 < 2 else ("mid" if si % 7 < 5 else "fast")
        n = per_subsystem
        if scope == "country":
            for k, route in enumerate(ROUTES):
                add(f"{sub}.p{k}", sub, "policy", scope, "fast", domain=sub, route=route, step=0.1)
            n -= 3
        for k in range(n):
            if k < n * 0.35:
                add(f"{sub}.x{k}", sub, "stock", scope, tier, decay=round(r.uniform(0.2, 0.5), 3),
                    noise=0.01 if k == 0 else 0.0)
            else:
                add(f"{sub}.a{k}", sub, "aux", scope, "fast")
    vmap = {v["id"]: v for v in variables}
    targets = [v["id"] for v in variables if v["kind"] != "policy"]
    sources = [v["id"] for v in variables]
    shape_names = [s for s, _ in SHAPES]
    shape_weights = [w for _, w in SHAPES]

    relations = []
    for k in range(int(relation_ratio * len(variables))):
        dst = r.choice(targets)
        src = r.choice(sources)
        if src == dst:
            continue
        s, d = vmap[src], vmap[dst]
        rel = dict(id=f"r{k}", **{"from": src}, to=dst, sign=r.choice("+-"),
                   combine="multiply" if r.random() < 0.15 else "add", gain=round(r.uniform(0.05, 0.3), 3),
                   shape=dict(type=r.choices(shape_names, shape_weights)[0], params=None),
                   delay=dict(type="none"), evidence="D", dispute="low", source=[], explain="合成")
        # 沒有延遲的輔助變數關係只能由前面的指向後面的，確保沒有代數迴圈
        loop_risk = s["kind"] == "aux" and d["kind"] == "aux" and order[src] >= order[dst]
        if loop_risk or r.random() < 0.15:
            rel["delay"] = dict(type="first_order", quarters=r.choice([1, 2, 4, 8]))
        pair = (s["scope"], d["scope"])
        if pair == ("world", "country"):
            rel["link"] = "broadcast"
        elif pair == ("country", "world"):
            rel["link"] = "aggregate"
        elif pair == ("country", "country") and r.random() < 0.15:
            rel["link"], rel["network"] = "network", r.choice(KINDS)
        if r.random() < 0.10:
            rel["moderator"] = dict(var=r.choice([v for v in sources if vmap[v]["scope"] == "world"]), gain=0.5)
        if r.random() < 0.10:
            rel["condition"] = dict(var=wsubs[0] + ".x0", op=">", value=0.3)
        if r.random() < 0.20:
            rel["regime"] = dict(crisis=1.5, conflict=2.0)
        relations.append(rel)
    for k, kind in enumerate(KINDS[:3]):
        v = next(x["id"] for x in variables if x["scope"] == "country" and x["kind"] == "aux"
                 and x["subsystem"] == subs[k])
        relations.append(dict(id=f"c{k}", **{"from": v}, to=v, link="cascade", network=kind, rounds=2, sign="+",
                              combine="add", gain=0.5, shape=dict(type="linear", params=None),
                              delay=dict(type="none"), evidence="D", dispute="low", source=[], explain="合成"))

    ids = [f"C{k:02d}" for k in range(countries)]
    country_vars = [v["id"] for v in variables if v["scope"] == "country" and v["kind"] != "policy"]
    actors = [dict(id=c, name=c, detail="high", control="player" if k == 0 else "system",
                   goals={v: round(r.uniform(-1, 1), 2) for v in r.sample(country_vars, 5)})
              for k, c in enumerate(ids)]
    flows = [dict(kind=kind, **{"from": a}, to=b, dependence=round(r.uniform(0.1, 0.6), 2))
             for kind in KINDS for a in ids for b in ids if a != b and r.random() < 0.4]
    evs = []
    for k in range(events):
        scope = "country" if k % 2 == 0 else "world"
        pool = [v["id"] for v in variables if v["scope"] == scope and v["kind"] != "policy"]
        evs.append(dict(id=f"e{k}", name=f"e{k}", subsystem=r.choice(subs + wsubs), scope=scope, base_rate=0.03,
                        drivers=[dict(var=v, gain=1.5) for v in r.sample(pool, 2)],
                        coupling=[dict(subsystem=s, gain=0.3) for s in r.sample(subs + wsubs, 2)],
                        scale=dict(dist="pareto", alpha=1.8, xmin=0.05, cap=0.5),
                        effects=[dict(var=v, gain=r.choice([-0.3, 0.3])) for v in r.sample(pool, 3)],
                        warning=k % 2, evidence="D"))
    rel_ids = r.sample([x["id"] for x in relations if x["id"].startswith("r")], assumptions)
    assum = [dict(id=f"a{k}", target=dict(type="relation", id=rid), range=[0.5, 1.5], draw="uniform",
                  public=k % 2 == 0, signals=["合成"], basis="合成") for k, rid in enumerate(rel_ids)]
    support = next(v["id"] for v in variables if v["scope"] == "country" and v["kind"] == "aux")
    manifest = dict(
        pack_version="synthetic", schema_version="S0.1", date="2026-12-25", changes=["合成資料，只供量測"],
        subsystems=subs + wsubs,
        regime=dict(var=wsubs[0] + ".x0", levels=[dict(name="peace"), dict(name="crisis", enter=0.6, exit=0.5),
                                                  dict(name="conflict", enter=0.8, exit=0.7)]),
        institutions=dict(support_var=support, routes=dict(executive=dict(base=1.0),
                                                           budget=dict(base=0.7, slope=0.6, amend=0.15),
                                                           law=dict(base=0.4, slope=0.8, amend=0.2))),
    )
    return dict(manifest=manifest, variables=variables, relations=relations, actors=actors, flows=flows,
                events=evs, assumptions=assum, scenarios=[dict(id="s", name="s", basis="合成", init={})],
                sources=[])

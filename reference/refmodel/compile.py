"""把資料包展開成可計算的陣列。

資料包裡的變數與關係是「樣板」。這裡依行動者清單，把每個國家變數複製成每國一份，
把每條關係展開成一條條「實例邊」，再依計算順序分組，讓引擎可以整批用 numpy 計算。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pack import Pack

KIND_STOCK, KIND_AUX, KIND_POLICY, KIND_EXOG = 0, 1, 2, 3
KIND_CODE = {"stock": KIND_STOCK, "flow": KIND_AUX, "aux": KIND_AUX, "policy": KIND_POLICY, "exog": KIND_EXOG}
TIER_CODE = {"fast": 0, "mid": 1, "slow": 2}
SHAPE_CODE = {"linear": 0, "diminishing": 1, "threshold": 2, "increasing": 3, "depreciating": 4, "hysteresis": 5}
SHAPE_DEFAULTS = {
    "linear": (0.0, 0.0, 0.0),
    "diminishing": (3.0, 0.0, 0.0),  # k
    "threshold": (0.3, 20.0, 0.0),  # theta, steep, below
    "increasing": (2.0, 3.0, 0.0),  # k, cap
    "depreciating": (1.0, 0.1, 0.0),  # half, recover
    "hysteresis": (0.3, 0.1, 0.0),  # up, down
}
SHAPE_PARAM_NAMES = {
    "linear": (),
    "diminishing": ("k",),
    "threshold": ("theta", "steep", "below"),
    "increasing": ("k", "cap"),
    "depreciating": ("half", "recover"),
    "hysteresis": ("up", "down"),
}


@dataclass
class Group:
    """同一批計算的實例邊，以及它們的終點。"""

    start: int
    stop: int
    tg: np.ndarray  # 這一批要更新的變數實例
    n_add: int  # 前 n_add 條是相加，其餘是相乘
    add_pos: np.ndarray
    add_starts: np.ndarray
    mul_pos: np.ndarray
    mul_starts: np.ndarray
    by_shape: dict[int, np.ndarray] = field(default_factory=dict)
    delayed: np.ndarray = None
    cond: np.ndarray = None
    mod: np.ndarray = None


@dataclass
class Model:
    """展開後的模型。所有陣列一經建立就不再改動。"""

    pack: Pack
    countries: list[str]
    names: list[str]
    index: dict[tuple[str, int], int]
    subsystems: list[str]
    # 變數實例
    vmin: np.ndarray
    vmax: np.ndarray
    ref: np.ndarray
    scale: np.ndarray
    init: np.ndarray
    kind: np.ndarray
    tier: np.ndarray
    decay: np.ndarray
    trend: np.ndarray
    noise: np.ndarray
    owner: np.ndarray
    # 實例邊
    e_src: np.ndarray
    e_dst: np.ndarray
    e_gain: np.ndarray
    e_p1: np.ndarray
    e_p2: np.ndarray
    e_p3: np.ndarray
    e_tau: np.ndarray
    e_dcol: np.ndarray
    e_ucol: np.ndarray
    e_hcol: np.ndarray
    e_cond_i: np.ndarray
    e_cond_op: np.ndarray
    e_cond_v: np.ndarray
    e_mod_i: np.ndarray
    e_mod_g: np.ndarray
    e_regm: np.ndarray
    e_aidx: np.ndarray
    e_tmpl: np.ndarray
    n_delay: int
    n_usage: int
    n_hyst: int
    aux_groups: list[Group]
    stock_groups: list[Group]  # 依速度層：快、中、慢
    # 政策槓桿
    pol_inst: np.ndarray
    pol_step: np.ndarray
    pol_route: np.ndarray
    pol_of_country: np.ndarray  # (C, Pmax)，不足處為 -1
    pol_rec: np.ndarray  # 變數實例 → 政策槓桿序號，不是槓桿者為 -1
    # 行動者
    goal_w: np.ndarray  # (C, N)
    obs_noise: np.ndarray
    belief_rate: np.ndarray
    learn_rate: np.ndarray
    is_system: np.ndarray
    player: int
    weight: np.ndarray
    # 制度
    support_inst: np.ndarray
    route_names: list[str]
    route_base: np.ndarray
    route_slope: np.ndarray
    route_amend: np.ndarray
    # 事件
    ev_names: list[str]
    ev_rate: np.ndarray
    ev_alpha: np.ndarray
    ev_xmin: np.ndarray
    ev_cap: np.ndarray
    ev_warn: np.ndarray
    ev_sub: np.ndarray
    ev_aidx: np.ndarray
    ev_coup: np.ndarray
    drv_ev: np.ndarray
    drv_var: np.ndarray
    drv_gain: np.ndarray
    eff_ev: np.ndarray
    eff_var: np.ndarray
    eff_gain: np.ndarray
    # 網路連鎖
    cascades: list[tuple[np.ndarray, np.ndarray, float, int]]
    # 世界假設
    as_lo: np.ndarray
    as_hi: np.ndarray
    as_public: np.ndarray
    # 體制
    regime_inst: int
    regime_enter: np.ndarray
    regime_exit: np.ndarray
    regime_names: list[str]

    @property
    def n_var(self) -> int:
        return len(self.names)

    @property
    def n_edge(self) -> int:
        return len(self.e_src)

    def var(self, vid: str, country: str | None = None) -> int:
        """查出一個變數實例的序號。"""
        c = -1 if country is None else self.countries.index(country)
        return self.index[(vid, c)]


def compile_pack(pack: Pack) -> Model:
    d = pack.data
    manifest = d["manifest"]
    actors = d["actors"]
    countries = [a["id"] for a in actors]
    C = len(countries)
    cidx = {c: i for i, c in enumerate(countries)}
    high = [a["detail"] == "high" for a in actors]
    variables = d["variables"]
    vmap = {v["id"]: v for v in variables}
    subsystems = list(manifest.get("subsystems") or sorted({v["subsystem"] for v in variables}))
    for v in variables:
        if v["subsystem"] not in subsystems:
            subsystems.append(v["subsystem"])
    sub_idx = {s: i for i, s in enumerate(subsystems)}

    # ---- 變數實例：世界變數一份，國家變數每國一份（高詳細度變數只給高詳細度國家）
    names: list[str] = []
    index: dict[tuple[str, int], int] = {}
    rows: list[tuple[dict, int]] = []
    for v in variables:
        if v["scope"] == "world":
            index[(v["id"], -1)] = len(rows)
            names.append(v["id"])
            rows.append((v, -1))
    for c in range(C):
        for v in variables:
            if v["scope"] == "country" and (v.get("detail", "core") == "core" or high[c]):
                index[(v["id"], c)] = len(rows)
                names.append(f"{v['id']}@{countries[c]}")
                rows.append((v, c))
    N = len(rows)

    def arr(fn, dtype=np.float64):
        return np.array([fn(v) for v, _ in rows], dtype=dtype)

    vmin, vmax = arr(lambda v: v["min"]), arr(lambda v: v["max"])
    kind = arr(lambda v: KIND_CODE[v["kind"]], np.int64)
    tier = arr(lambda v: TIER_CODE[v["tier"]], np.int64)
    owner = np.array([c for _, c in rows], dtype=np.int64)

    def resolve(vid: str, c: int) -> int:
        """把樣板變數解析成實例；國家變數用 c，世界變數忽略 c。找不到回傳 -1。"""
        if vmap[vid]["scope"] == "world":
            return index[(vid, -1)]
        return index.get((vid, c), -1)

    # ---- 流動網路
    W: dict[str, np.ndarray] = {}
    for f in d["flows"]:
        W.setdefault(f["kind"], np.zeros((C, C)))[cidx[f["from"]], cidx[f["to"]]] = f["dependence"]

    # ---- 世界假設：第 0 欄固定為 1，代表沒有假設
    assumptions = d["assumptions"]
    as_rel = {a["target"]["id"]: i + 1 for i, a in enumerate(assumptions) if a["target"]["type"] == "relation"}
    as_evt = {a["target"]["id"]: i + 1 for i, a in enumerate(assumptions) if a["target"]["type"] == "event"}

    # ---- 體制
    regime = manifest.get("regime")
    regime_names = [lv["name"] for lv in regime["levels"]] if regime else ["default"]
    R = len(regime_names)

    # ---- 實例邊
    weight = np.array([a.get("weight", 1.0) for a in actors])
    edges: list[dict] = []
    cascades = []
    for ti, r in enumerate(d["relations"]):
        link = r.get("link", "same")
        if link == "cascade":
            inst = np.array([index.get((r["from"], c), -1) for c in range(C)])
            cascades.append((inst, W[r["network"]], r["gain"] * (1 if r["sign"] == "+" else -1), r.get("rounds", 2)))
            continue
        pairs: list[tuple[int, int, float, int]] = []  # (起點實例, 終點實例, 權重, 用來解析條件的國家)
        if link == "same":
            if vmap[r["from"]]["scope"] == "world":
                pairs.append((index[(r["from"], -1)], index[(r["to"], -1)], 1.0, -1))
            else:
                pairs += [(index[(r["from"], c)], index[(r["to"], c)], 1.0, c) for c in range(C)
                          if (r["from"], c) in index and (r["to"], c) in index]
        elif link == "broadcast":
            pairs += [(index[(r["from"], -1)], index[(r["to"], c)], 1.0, c) for c in range(C) if (r["to"], c) in index]
        elif link == "aggregate":
            have = [c for c in range(C) if (r["from"], c) in index]
            total = weight[have].sum()
            pairs += [(index[(r["from"], c)], index[(r["to"], -1)], weight[c] / total, c) for c in have]
        elif link == "network":
            w = W[r["network"]]
            pairs += [(index[(r["from"], i)], index[(r["to"], j)], w[i, j], j)
                      for i in range(C) for j in range(C)
                      if w[i, j] > 0 and (r["from"], i) in index and (r["to"], j) in index]
        shape = r["shape"]["type"]
        given = r["shape"].get("params") or {}
        p = list(SHAPE_DEFAULTS[shape])
        for k, name in enumerate(SHAPE_PARAM_NAMES[shape]):
            if name in given:
                p[k] = float(given[name])
        sign = 1.0 if r["sign"] == "+" else -1.0
        regm = [r.get("regime", {}).get(name, 1.0) for name in regime_names]
        tau = r["delay"]["quarters"] if r["delay"]["type"] == "first_order" else 0.0
        for src, dst, w, c in pairs:
            cond_i, mod_i = -1, -1
            if "condition" in r:
                cond_i = resolve(r["condition"]["var"], c)
                if cond_i < 0:
                    continue  # 條件變數在這個國家不存在，關係不成立
            if "moderator" in r:
                mod_i = resolve(r["moderator"]["var"], c)
            edges.append(dict(
                src=src, dst=dst, gain=sign * r["gain"] * w, shape=SHAPE_CODE[shape], p=p, tau=tau,
                mult=r["combine"] == "multiply", cond_i=cond_i,
                cond_op=(1.0 if r["condition"]["op"] == ">" else -1.0) if "condition" in r else 0.0,
                cond_v=r["condition"]["value"] if "condition" in r else 0.0,
                mod_i=mod_i, mod_g=r["moderator"]["gain"] if "moderator" in r and mod_i >= 0 else 0.0,
                regm=regm, aidx=as_rel.get(r["id"], 0), tmpl=ti,
            ))

    # ---- 輔助變數的計算層級：沒有延遲的關係決定先後
    level = np.where(kind == KIND_AUX, 1, 0)
    indeg = np.zeros(N, dtype=np.int64)
    out: dict[int, list[int]] = {}
    for e in edges:
        if e["tau"] == 0 and kind[e["src"]] == KIND_AUX and kind[e["dst"]] == KIND_AUX:
            out.setdefault(e["src"], []).append(e["dst"])
            indeg[e["dst"]] += 1
    queue = [i for i in range(N) if kind[i] == KIND_AUX and indeg[i] == 0]
    done = 0
    while queue:
        i = queue.pop()
        done += 1
        for j in out.get(i, ()):
            level[j] = max(level[j], level[i] + 1)
            indeg[j] -= 1
            if indeg[j] == 0:
                queue.append(j)
    if done != int((kind == KIND_AUX).sum()):
        raise ValueError("輔助變數之間有代數迴圈，請先以 pack.validate 檢查資料包")
    L = int(level.max()) if N else 0

    # ---- 分組：輔助變數依層級，存量依速度層
    def group_of(dst: int) -> int:
        return int(level[dst]) - 1 if kind[dst] == KIND_AUX else L + int(tier[dst])

    edges = [e for e in edges if kind[e["dst"]] != KIND_POLICY]
    edges.sort(key=lambda e: (group_of(e["dst"]), e["mult"], e["dst"]))
    E = len(edges)

    def earr(key, dtype=np.float64):
        return np.array([e[key] for e in edges], dtype=dtype)

    e_dst = earr("dst", np.int64)
    e_shape = earr("shape", np.int64)
    e_tau = earr("tau")
    e_mult = earr("mult", bool)
    e_group = np.array([group_of(int(x)) for x in e_dst], dtype=np.int64)

    def state_cols(mask: np.ndarray) -> tuple[np.ndarray, int]:
        col = np.full(E, -1, dtype=np.int64)
        col[mask] = np.arange(int(mask.sum()))
        return col, int(mask.sum())

    e_dcol, n_delay = state_cols(e_tau > 0)
    e_ucol, n_usage = state_cols(e_shape == SHAPE_CODE["depreciating"])
    e_hcol, n_hyst = state_cols(e_shape == SHAPE_CODE["hysteresis"])
    e_cond_i = earr("cond_i", np.int64)
    e_mod_i = earr("mod_i", np.int64)

    def make_group(g: int, targets: np.ndarray) -> Group:
        pos = np.nonzero(e_group == g)[0]
        start, stop = (int(pos[0]), int(pos[-1]) + 1) if len(pos) else (0, 0)
        n_add = int((~e_mult[start:stop]).sum())
        tg = np.sort(targets)

        def segments(lo: int, hi: int):
            dst = e_dst[lo:hi]
            if len(dst) == 0:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
            starts = np.concatenate(([0], np.nonzero(np.diff(dst))[0] + 1))
            return np.searchsorted(tg, dst[starts]), starts

        add_pos, add_starts = segments(start, start + n_add)
        mul_pos, mul_starts = segments(start + n_add, stop)
        rel = np.arange(stop - start)
        sh = e_shape[start:stop]
        return Group(
            start=start, stop=stop, tg=tg, n_add=n_add,
            add_pos=add_pos, add_starts=add_starts, mul_pos=mul_pos, mul_starts=mul_starts,
            by_shape={int(s): rel[sh == s] for s in np.unique(sh) if s != 0},
            delayed=rel[e_tau[start:stop] > 0],
            cond=rel[e_cond_i[start:stop] >= 0],
            mod=rel[e_mod_i[start:stop] >= 0],
        )

    aux_groups = [make_group(g, np.nonzero((kind == KIND_AUX) & (level == g + 1))[0]) for g in range(L)]
    is_stock = (kind == KIND_STOCK) | (kind == KIND_EXOG)
    stock_groups = [make_group(L + t, np.nonzero(is_stock & (tier == t))[0]) for t in range(3)]

    # ---- 政策槓桿
    pol_inst = np.nonzero(kind == KIND_POLICY)[0]
    route_cfg = manifest.get("institutions", {}).get("routes", {})
    route_names = sorted({rows[i][0]["route"] for i in pol_inst} | set(route_cfg) | {"executive"})
    pol_rec = np.full(N, -1, dtype=np.int64)
    pol_rec[pol_inst] = np.arange(len(pol_inst))
    per_country = [[k for k, i in enumerate(pol_inst) if owner[i] == c] for c in range(C)]
    pmax = max((len(x) for x in per_country), default=0)
    pol_of_country = np.full((C, max(pmax, 1)), -1, dtype=np.int64)
    for c, lst in enumerate(per_country):
        pol_of_country[c, :len(lst)] = lst

    # ---- 行動者目標
    goal_w = np.zeros((C, N))
    for c, a in enumerate(actors):
        for vid, w in a["goals"].items():
            if (vid, c) in index:
                goal_w[c, index[(vid, c)]] = w
    sv = manifest.get("institutions", {}).get("support_var")
    support_inst = np.array([index.get((sv, c), -1) if sv else -1 for c in range(C)], dtype=np.int64)
    players = [c for c, a in enumerate(actors) if a["control"] == "player"]

    # ---- 事件實例
    ev_names, ev_meta = [], []
    drv, eff = [], []
    for ev in d["events"]:
        for c in ([-1] if ev["scope"] == "world" else range(C)):
            k = len(ev_names)
            ev_names.append(ev["id"] if c < 0 else f"{ev['id']}@{countries[c]}")
            ev_meta.append(ev)
            for x in ev.get("drivers", []):
                i = resolve(x["var"], c)
                if i >= 0:
                    drv.append((k, i, x["gain"]))
            for x in ev["effects"]:
                i = resolve(x["var"], c)
                if i >= 0:
                    eff.append((k, i, x["gain"]))
    Ev = len(ev_names)
    ev_coup = np.zeros((Ev, len(subsystems)))
    for k, ev in enumerate(ev_meta):
        for cp in ev.get("coupling", []):
            ev_coup[k, sub_idx[cp["subsystem"]]] = cp["gain"]

    def col(seq, j, dtype):
        return np.array([x[j] for x in seq], dtype=dtype)

    return Model(
        pack=pack, countries=countries, names=names, index=index, subsystems=subsystems,
        vmin=vmin, vmax=vmax, ref=arr(lambda v: v.get("ref", v["init"])), scale=vmax - vmin,
        init=arr(lambda v: v["init"]), kind=kind, tier=tier,
        decay=arr(lambda v: v.get("decay", 0.0)), trend=arr(lambda v: v.get("trend", 0.0)),
        noise=arr(lambda v: v.get("noise", 0.0)), owner=owner,
        e_src=earr("src", np.int64), e_dst=e_dst, e_gain=earr("gain"),
        e_p1=np.array([e["p"][0] for e in edges]), e_p2=np.array([e["p"][1] for e in edges]),
        e_p3=np.array([e["p"][2] for e in edges]), e_tau=e_tau,
        e_dcol=e_dcol, e_ucol=e_ucol, e_hcol=e_hcol,
        e_cond_i=e_cond_i, e_cond_op=earr("cond_op"), e_cond_v=earr("cond_v"),
        e_mod_i=e_mod_i, e_mod_g=earr("mod_g"),
        e_regm=np.array([e["regm"] for e in edges], dtype=np.float64).reshape(E, R),
        e_aidx=earr("aidx", np.int64), e_tmpl=earr("tmpl", np.int64),
        n_delay=n_delay, n_usage=n_usage, n_hyst=n_hyst,
        aux_groups=aux_groups, stock_groups=stock_groups,
        pol_inst=pol_inst, pol_step=np.array([rows[i][0]["step"] for i in pol_inst], dtype=np.float64),
        pol_route=np.array([route_names.index(rows[i][0]["route"]) for i in pol_inst], dtype=np.int64),
        pol_of_country=pol_of_country, pol_rec=pol_rec,
        goal_w=goal_w,
        obs_noise=np.array([a.get("obs_noise", 0.05) for a in actors]),
        belief_rate=np.array([a.get("belief_rate", 0.3) for a in actors]),
        learn_rate=np.array([a.get("learn_rate", 0.1) for a in actors]),
        is_system=np.array([a["control"] == "system" for a in actors]),
        player=players[0] if players else -1, weight=weight,
        support_inst=support_inst, route_names=route_names,
        route_base=np.array([route_cfg.get(r, {}).get("base", 1.0) for r in route_names]),
        route_slope=np.array([route_cfg.get(r, {}).get("slope", 0.0) for r in route_names]),
        route_amend=np.array([route_cfg.get(r, {}).get("amend", 0.0) for r in route_names]),
        ev_names=ev_names,
        ev_rate=np.array([ev["base_rate"] for ev in ev_meta], dtype=np.float64),
        ev_alpha=np.array([ev["scale"]["alpha"] for ev in ev_meta], dtype=np.float64),
        ev_xmin=np.array([ev["scale"]["xmin"] for ev in ev_meta], dtype=np.float64),
        ev_cap=np.array([ev["scale"]["cap"] for ev in ev_meta], dtype=np.float64),
        ev_warn=np.array([ev.get("warning", 0) for ev in ev_meta], dtype=np.int64),
        ev_sub=np.array([sub_idx[ev["subsystem"]] for ev in ev_meta], dtype=np.int64),
        ev_aidx=np.array([as_evt.get(ev["id"], 0) for ev in ev_meta], dtype=np.int64),
        ev_coup=ev_coup,
        drv_ev=col(drv, 0, np.int64), drv_var=col(drv, 1, np.int64), drv_gain=col(drv, 2, np.float64),
        eff_ev=col(eff, 0, np.int64), eff_var=col(eff, 1, np.int64), eff_gain=col(eff, 2, np.float64),
        cascades=cascades,
        as_lo=np.array([a["range"][0] for a in assumptions], dtype=np.float64),
        as_hi=np.array([a["range"][1] for a in assumptions], dtype=np.float64),
        as_public=np.array([a["public"] for a in assumptions], dtype=bool),
        regime_inst=index[(regime["var"], -1)] if regime else -1,
        regime_enter=np.array([lv.get("enter", -np.inf) for lv in regime["levels"]]) if regime else np.zeros(1),
        regime_exit=np.array([lv.get("exit", -np.inf) for lv in regime["levels"]]) if regime else np.zeros(1),
        regime_names=regime_names,
    )

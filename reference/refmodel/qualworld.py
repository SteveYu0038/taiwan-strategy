"""分級試跑的延伸：在同一套因果圖上接上各國決策與事件，再比較有無兩者的差別。

用法：
    python -m reference.refmodel.qualworld <資料夾> [--countries 10] [--quarters 32]
                                            [--universes 20] [--seed 1] [--json 報告.json]

這是驗證用的試跑，不是遊戲本體，也不是定案的演算法。各國目標、事件對應到哪些
變數、所有數值範圍都是技術端暫定的設計假設（證據等級 D），設定檔在同一個資料夾：
qual_defaults.json、qual_actors.json、qual_events.json。

各國決策的做法（對應「類玩家」的五個特徵）：
- 目標：每國對幾個目標各有不同的重視程度；達到期望就不再加碼（滿意即止）。
- 有限資訊與誤判：每國只依自己「認知中的因果關係」估計槓桿的效果，認知有誤差，
  而且只看線性的近似，看不到門檻與調節；估計對手時用自己的價值觀去想像對方。
- 有限行動力：每季只動用效果最明顯的少數幾個槓桿，偏離原本立場越遠成本越高。
- 內部壓力：因果圖中流向政策變數的邊仍然作用，會把政策推離決策者想要的位置。
- 對手意圖：每國抽選一個意圖強度；雙邊緊張越高，越願意用施壓手段傷害對方。
事件的做法：每季每個位置抽一次，觸發條件越強發生率越高，規模是厚尾分布；
存量受到一次性的損失，其他變數受到會逐季消退的推力。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .qualrun import DEFAULTS, SYMMETRIC_WHO, Catalog, Universe, _draw, run, shock_test

HERE = Path(__file__).parent
ACTORS = json.loads((HERE / "qual_actors.json").read_text(encoding="utf-8"))
EVENTS = json.loads((HERE / "qual_events.json").read_text(encoding="utf-8"))


class World(Universe):
    def __init__(self, cat: Catalog, n: int, seed: int, decisions: bool = True, events: bool = True):
        super().__init__(cat, n, seed)
        self.use_decisions, self.use_events = decisions, events
        self.event_count: dict[str, int] = {}
        self.moves = 0
        self._setup_decisions()
        self._setup_events()

    # ------------------------------------------------------------------ 決策
    def _slot(self, vid: str, who: str, s: str, o: str):
        v = self.cat.var[vid]
        scope = v.get("scope", "country")
        if scope == "world":
            return "W"
        if "third" in who:
            return None
        if scope == "country":
            return {"self": s, "other": o}.get(who)
        if v.get("pair_direction") != "directed" or who in SYMMETRIC_WHO:
            return "A|B"
        return {"self_to_other": f"{s}>{o}", "other_to_self": f"{o}>{s}"}.get(who)

    def _setup_decisions(self):
        cat, d, rng, n = self.cat, DEFAULTS["decisions"], self.rng, self.n
        slots = {"world": ["W"], "country": ["A", "B"]}
        index: dict[tuple, int] = {}
        for vid in cat.ids:
            v = cat.var[vid]
            scope = v.get("scope", "country")
            names = slots.get(scope) or (["A>B", "B>A"] if v.get("pair_direction") == "directed" else ["A|B"])
            for sl in names:
                index[(vid, sl)] = len(index)
        # 兩個國家（甲、乙）之間的線性近似：adj[終點, 起點]
        adj = np.zeros((len(index), len(index)))
        for e in cat.edges:
            p = self.params.get(e["id"])
            if p is None or e.get("role") != "direct" or not e.get("to") or not np.isscalar(p["sign"]):
                continue
            fv, tv = cat.root(e["from"]["var"]), e["to"].get("var")
            if tv not in cat.var:
                continue
            tv = cat.root(tv)
            target = cat.var[tv]
            reach = (DEFAULTS["stock_rate_by_tier"][target.get("tier") or "mid"] * d["stock_horizon_quarters"]
                     if target.get("kind") == "stock" else 0.5)
            for s, o in (("A", "B"), ("B", "A")):
                a = self._slot(fv, e["from"].get("who") or "self", s, o)
                b = self._slot(tv, e["to"].get("who") or "self", s, o)
                if a is not None and b is not None:
                    adj[index[(tv, b)], index[(fv, a)]] += p["sign"] * p["gain"] * reach
        goals = [g for g in ACTORS["goals"] if g["var"] in cat.var]
        self.goals_c = [g for g in goals if cat.var[g["var"]].get("scope", "country") == "country"]
        self.goal_p = next((g for g in goals if cat.var[g["var"]].get("scope") == "pair"), None)
        levers = [vid for vid in cat.ids if cat.var[vid].get("kind") == "policy" and vid not in self.clock]
        self.levers_c = [v for v in levers if cat.var[v].get("scope", "country") == "country"]
        self.levers_p = [v for v in levers if cat.var[v].get("scope") == "pair"]
        rows_own = [index[(cat.root(g["var"]), "A")] for g in self.goals_c]
        rows_riv = [index[(cat.root(g["var"]), "B")] for g in self.goals_c]
        cols_c = [index[(v, "A")] for v in self.levers_c]
        cols_p = [index[(v, "A>B") if (v, "A>B") in index else (v, "A|B")] for v in self.levers_p]
        row_thr = None
        if self.goal_p:
            tv = cat.root(self.goal_p["var"])
            row_thr = index[(tv, "A>B") if (tv, "A>B") in index else (tv, "A|B")]
        sigma = _draw(rng, d["perception_noise"])
        self.view = []  # 每國認知中的「槓桿對目標」效果
        for _ in range(n):
            mine = adj * (1 + sigma * rng.standard_normal(adj.shape))
            total, power = np.zeros_like(adj), np.eye(len(index))
            for _ in range(d["lookahead_walk"]):
                power = mine @ power
                total += power
            self.view.append({
                "c_own": total[np.ix_(rows_own, cols_c)], "p_own": total[np.ix_(rows_own, cols_p)],
                "p_riv": total[np.ix_(rows_riv, cols_p)],
                "c_thr": total[row_thr, cols_c] if row_thr is not None else np.zeros(len(cols_c)),
                "p_thr": total[row_thr, cols_p] if row_thr is not None else np.zeros(len(cols_p)),
            })
        self.weight = rng.uniform(*d["goal_weight"], (n, len(self.goals_c)))
        self.weight_thr = rng.uniform(*d["goal_weight"], n)
        self.intent = rng.uniform(*d["intent"], n)
        self.direction = np.array([g["direction"] for g in self.goals_c], dtype=float)
        if self.use_decisions:
            self.stance = {v: self.x0[v].copy() for v in levers}

    def _lever_rows(self, vid: str):
        """組成各自獨立的槓桿只動第一個組成，其餘全部一起動。"""
        return [0] if self.cat.var[vid].get("components_type") == "group" else slice(None)

    def _decide(self):
        d, n, cat = DEFAULTS["decisions"], self.n, self.cat
        now = np.array([self.x[cat.root(g["var"])].mean(axis=0) for g in self.goals_c]).T        # (國, 目標)
        start = np.array([self.x0[cat.root(g["var"])].mean(axis=0) for g in self.goals_c]).T
        want = start + self.direction * d["aspiration_gap"]
        mu = self.weight * self.direction * np.maximum(0.0, self.direction * (want - now))      # 還差多少才滿意
        mu_thr = np.zeros((n, n))
        if self.goal_p:
            tv = cat.root(self.goal_p["var"])
            gap = self.x[tv].mean(axis=0) - (self.x0[tv].mean(axis=0) - d["aspiration_gap"])
            mu_thr = -self.weight_thr[:, None] * np.maximum(0.0, gap) * self.off_diag
        tension = self.x["v_international_01"].mean(axis=0) if "v_international_01" in self.x else np.full((n, n), 0.5)
        hostile = self.intent[:, None] * np.maximum(0.0, tension - 0.5) * 2 * self.off_diag
        for i in range(n):
            view = self.view[i]
            drift_c = np.array([(self.stance[v] - self.x0[v])[self._lever_rows(v)][..., i].mean() for v in self.levers_c])
            want_c = mu[i] @ view["c_own"] + mu_thr[i].min() * view["c_thr"] - d["stance_cost"] * drift_c
            harm = -(self.weight[i] * self.direction) @ view["p_riv"]          # 用自己的價值觀想像對方在乎什麼
            base_p = mu[i] @ view["p_own"]
            want_p = np.zeros((n, len(self.levers_p)))
            for k, v in enumerate(self.levers_p):
                drift = (self.stance[v] - self.x0[v]).mean(axis=0)[i]
                want_p[:, k] = base_p[k] + mu_thr[i] * view["p_thr"][k] + hostile[i] * harm[k] - d["stance_cost"] * drift
            want_p[i] = 0.0
            scores = np.concatenate([want_c, want_p.ravel()])
            for pick in np.argsort(-np.abs(scores))[: d["levers_per_quarter"]]:
                move = d["step"] * np.tanh(d["sensitivity"] * scores[pick])
                if abs(move) < 1e-4:
                    continue
                self.moves += 1
                if pick < len(self.levers_c):
                    v = self.levers_c[pick]
                    self.stance[v][self._lever_rows(v), i] += move
                else:
                    j, k = divmod(pick - len(self.levers_c), len(self.levers_p))
                    v = self.levers_p[k]
                    self.stance[v][:, i, j] += move
        for v in self.stance:
            np.clip(self.stance[v], 0, 1, out=self.stance[v])

    # ------------------------------------------------------------------ 事件
    def _setup_events(self):
        """事件原型優先讀資料裡的 where、trigger、trigger_conditions、shocks；資料沒有時才用暫定設定檔。"""
        d, rng, cat, n = DEFAULTS["events"], self.rng, self.cat, self.n
        source = [p for p in cat.prototypes if p.get("where")]
        self.events_from_data = bool(source)
        source = source or EVENTS["prototypes"]

        def clean(end):
            if not end or end.get("var") not in cat.var:
                return None
            vid = cat.root(end["var"])
            v = cat.var[vid]
            default = "self" if v.get("scope", "country") != "pair" else (
                "self_to_other" if v.get("pair_direction") == "directed" else "pair")
            sign = end.get("direction")
            # 方向沒有定論的（資料寫 null），每個國家各抽一次
            sign = rng.choice([-1.0, 1.0], size=n) if sign is None else np.full(n, float(sign))
            comps = cat.comps(vid)
            return {"var": vid, "who": end.get("who") or default, "sign": sign,
                    "comp": comps.index(end["component"]) if end.get("component") in comps else None}

        self.protos = []
        for p in source:
            item = {"id": p["id"], "where": p["where"], "trigger": clean(p.get("trigger")),
                    "conditions": [c for c in map(clean, p.get("trigger_conditions") or []) if c],
                    "shocks": [c for c in map(clean, p.get("shocks") or []) if c],
                    "flip": bool(p.get("forces_policy_change")),
                    "rate": _draw(rng, d["base_rate_per_quarter"], log=True)}
            self.event_count[p["id"]] = 0
            if item["shocks"] or item["flip"]:
                self.protos.append(item)
        self.persist = _draw(rng, d["persistence"])
        self.offset = {s["var"]: np.zeros_like(self.x[s["var"]]) for p in self.protos for s in p["shocks"]}

    def _lean(self, end: dict, where: str) -> np.ndarray:
        """端點的值偏向觸發方向多少，換算到事件發生的位置：世界 (1,)、每國 (n,)、每對國家 (n,n)。"""
        n, x = self.n, self.x[end["var"]]
        arr = x.mean(axis=0) if end["comp"] is None else x[end["comp"]]
        if arr.ndim == 0:
            val = np.full((n, n), float(arr))
        elif arr.ndim == 1:
            val = np.broadcast_to(arr[None, :] if end["who"] == "other" else arr[:, None], (n, n))
        else:
            val = arr.T if end["who"] == "other_to_self" else arr
        lean = np.where(self.off_diag, end["sign"][:, None] * (val - 0.5), -np.inf)
        return lean if where == "pair" else lean.max(axis=1) if where == "country" else lean.max().reshape(1)

    def _spread(self, hit: np.ndarray, end: dict):
        """把發生位置上的衝擊量分配到受影響的變數上（多個來源時取影響最大的一個）。"""
        n = self.n
        m = np.full((n, n), hit[0]) if hit.size == 1 else np.broadcast_to(hit[:, None], (n, n)) if hit.ndim == 1 else hit
        m = np.where(self.off_diag, m * end["sign"][:, None], 0.0)

        def strongest(a, axis):
            if axis is None:
                return a.flat[np.abs(a).argmax()]
            pick = np.abs(a).argmax(axis=axis)
            return np.take_along_axis(a, np.expand_dims(pick, axis), axis).squeeze(axis)

        ndim = self.x[end["var"]].ndim - 1  # 0 世界、1 每國、2 每對國家
        if ndim == 0:
            return strongest(m, None)
        if ndim == 1:
            return strongest(m, 0 if end["who"] == "other" else 1)
        if end["who"] == "other_to_self":
            return m.T
        if end["who"] in SYMMETRIC_WHO or self.cat.var[end["var"]].get("pair_direction") != "directed":
            return np.where(np.abs(m) >= np.abs(m.T), m, m.T)
        return m

    def _events(self):
        d, rng, n = DEFAULTS["events"], self.rng, self.n
        for vid in self.offset:
            self.offset[vid] *= self.persist
        for p in self.protos:
            shape = {"world": (1,), "country": (n,), "pair": (n, n)}[p["where"]]
            chance = rng.random(shape)                      # 不論世界狀態都抽同樣多的亂數，兩次對照才比得起來
            size = np.minimum(d["magnitude_cap"], d["magnitude_scale"] * (1 + rng.pareto(d["pareto_alpha"], shape)))
            # 發生率以「每國每季」計；每對國家的事件平均分給各個對象，國家多時事件才不會暴增
            hazard = np.full(shape, p["rate"] / (max(n - 1, 1) if p["where"] == "pair" else 1))
            if p["trigger"]:
                hazard = hazard * (1 + d["trigger_boost"] * 2 * np.maximum(0.0, self._lean(p["trigger"], p["where"])))
            for cond in p["conditions"]:                    # 其他條件的影響較小
                hazard = hazard * (1 + 0.5 * d["trigger_boost"] * 2 * np.maximum(0.0, self._lean(cond, p["where"])))
            fire = chance < hazard
            if p["where"] == "pair":
                fire &= self.off_diag
            if not self.use_events or not fire.any():
                continue
            self.event_count[p["id"]] += int(fire.sum())
            hit = np.where(fire, size, 0.0)
            for s in p["shocks"]:
                amount = self._spread(hit, s)
                rows = slice(None) if s["comp"] is None else [s["comp"]]
                if self.cat.var[s["var"]].get("kind") == "stock":   # 存量：一次性的損失或增加
                    self.x[s["var"]][rows] = np.clip(self.x[s["var"]][rows] + amount, 0, 1)
                else:                                               # 其他：逐季消退的推力
                    self.offset[s["var"]][rows] += 2 * amount
            if p["flip"] and self.use_decisions and self.levers_c and p["where"] == "country":
                # 民意翻轉：把這個國家偏離原本立場最遠的槓桿強制反向
                for i in np.flatnonzero(fire):
                    drift = {v: (self.stance[v] - self.x0[v])[self._lever_rows(v)][..., i].mean() for v in self.levers_c}
                    v = max(drift, key=lambda k: abs(drift[k]))
                    r = self._lever_rows(v)
                    self.stance[v][r, i] = np.clip(2 * self.x0[v][r, i] - self.stance[v][r, i], 0, 1)
                    self.moves += 1
        if self.use_events:
            self.extra = self.offset

    def step(self):
        self._events()
        if self.use_decisions:
            self._decide()
        super().step()


def factory(decisions: bool, events: bool):
    return lambda cat, n, seed: World(cat, n, seed, decisions=decisions, events=events)


def butterfly(root: Path, countries: int, quarters: int, universes: int, seed: int, make) -> dict:
    """微小差異會不會被放大：同一個宇宙，只把一個國家的一個指標在開局時加 0.01。"""
    cat = Catalog(root)
    final, changed = [], []
    for u in range(universes):
        a, b = make(cat, countries, seed + u), make(cat, countries, seed + u)
        b.x["v_industry_03"][:, 0] += 0.01
        for _ in range(quarters):
            a.step()
            b.step()
        diff = np.abs(a.snapshot() - b.snapshot())
        final.append(float(diff.mean()))
        changed.append(float((diff > 0.01).mean()))
    return {"mean_abs_difference_at_end": round(float(np.mean(final)), 5),
            "share_of_values_changed_more_than_0.01": round(float(np.mean(changed)), 4),
            "max_share_in_one_universe": round(float(np.max(changed)), 4)}


def compare(root: Path, countries: int, quarters: int, universes: int, seed: int) -> dict:
    out = {"setup": {"countries": countries, "quarters": quarters, "universes": universes, "seed": seed}, "configs": {}}
    shocks = (("v_trade_07", 0.1), ("v_international_01", 0.95))
    for name, (dec, ev) in (("只有因果圖", (False, False)), ("加上各國決策", (True, False)),
                            ("加上事件", (False, True)), ("決策與事件都有", (True, True))):
        make = factory(dec, ev)
        base = run(root, countries, quarters, universes, seed, make=make)
        entry = {
            "repeatable": base["repeatable_with_same_seed"],
            "saturated_share_median": base["saturated_share_at_end"]["median"],
            "saturated_share_max": base["saturated_share_at_end"]["max"],
            "mean_abs_change_from_start": base["change_from_start"]["mean_abs"],
            "spread_of_change_across_universes": base["change_from_start"]["spread_across_universes_median"],
            "butterfly": butterfly(root, countries, quarters, universes, seed, make),
            "shocks": {},
        }
        for vid, value in shocks:
            r = shock_test(root, countries, quarters, universes, seed, vid, value, 4, 4, make=make)
            entry["shocks"][r["shock"]["name"]] = {
                "responding_variables": r["responding_variables"],
                "direction_differs_across_universes": r["direction_differs_across_universes"],
                "top": [f"{x['name']} {x['mean_peak']:+.3f}（{x['share_up']:.0%} 上升）" for x in r["responses"][:8]],
            }
        probe = World(Catalog(root), countries, seed, decisions=dec, events=ev)
        for _ in range(quarters):
            probe.step()
        entry["one_universe"] = {"events_fired": dict(probe.event_count) if ev else {}, "lever_moves": probe.moves,
                                 "event_mapping": "資料" if probe.events_from_data else "暫定設定檔",
                                 "levers": len(probe.levers_c) + len(probe.levers_p), "goals": len(probe.goals_c) + bool(probe.goal_p)}
        out["configs"][name] = entry
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="比較有無各國決策與事件時，世界模型因果圖的行為")
    parser.add_argument("root", type=Path)
    parser.add_argument("--countries", type=int, default=10)
    parser.add_argument("--quarters", type=int, default=32)
    parser.add_argument("--universes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    report = compare(args.root, args.countries, args.quarters, args.universes, args.seed)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, e in report["configs"].items():
        b = e["butterfly"]
        print(f"\n【{name}】可重現：{'是' if e['repeatable'] else '否'}；期末卡在上下限：中位數 {e['saturated_share_median']:.1%}，"
              f"最高 {e['saturated_share_max']:.1%}")
        print(f"  與起點的平均差距 {e['mean_abs_change_from_start']}；這個差距在各宇宙之間的標準差 {e['spread_of_change_across_universes']}")
        print(f"  開局加 0.01 的微小差異：期末有 {b['share_of_values_changed_more_than_0.01']:.1%} 的數值差了 0.01 以上"
              f"（單一宇宙最高 {b['max_share_in_one_universe']:.1%}）")
        one = e["one_universe"]
        print(f"  單一宇宙：槓桿調整 {one['lever_moves']} 次，事件 {sum(one['events_fired'].values())} 次 {one['events_fired'] or ''}")
        for shock, r in e["shocks"].items():
            print(f"  衝擊「{shock}」：{r['responding_variables']} 個變數有反應，其中 {r['direction_differs_across_universes']} 個方向因宇宙而異")
            print("    " + "；".join(r["top"][:5]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

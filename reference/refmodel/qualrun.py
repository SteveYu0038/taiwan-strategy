"""分級可運轉的試跑：只靠因果圖的方向與等級，讓世界模型先跑起來。

用法：
    python -m reference.refmodel.qualrun <資料夾> [--countries 10] [--quarters 32]
                                          [--universes 50] [--seed 1] [--json 報告.json]

這是驗證用的試跑工具，不是遊戲本體，也不是定案的演算法。它回答的問題是：
世界系統模型的因果圖在沒有任何校準數值的情況下，行為是否合理（會不會全部
卡在上下限、不同的宇宙是否真的走出不同的結果）。

做法與限制（全部是設計假設，證據等級 D）：
- 每個指標用 0 到 1 的刻度，0.5 是基準；起始值在基準附近隨機散開。
- 每條邊的強度、延遲、門檻依等級在 qual_defaults.json 的範圍內抽選，一個種子
  對應一個宇宙；同一個種子重跑結果完全相同。
- 流入存量的邊影響變化速度；流入流量、輔助與政策變數的邊影響水準。
- 政策變數在這裡只會被壓力推動，沒有任何國家在做決策；事件也沒有納入。
- 涉及第三國的邊略過。亂數使用 numpy 的產生器，不是引擎正式的計數器式亂數。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DEFAULTS = json.loads((Path(__file__).with_name("qual_defaults.json")).read_text(encoding="utf-8"))
SYMMETRIC_WHO = {"pair", "pair_self_third", "pair_other_third"}


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return next((v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), [])
    return data


class Catalog:
    """讀取變數與邊，合併同量變數，並把邊展開成「組成對組成」的實例。"""

    def __init__(self, root: Path):
        variables = _load(root / "model/variables.json") + _load(root / "model/candidate_variables.json")
        self.var = {v["id"]: v for v in variables}
        self.canon = {vid: vid for vid in self.var}
        for v in variables:
            other = v.get("same_as")
            if other in self.var:
                a, b = sorted((self.root(v["id"]), self.root(other)))
                self.canon[b] = a
        self.ids = sorted({self.root(vid) for vid in self.var})
        self.edges = _load(root / "model/edges.json")
        self.prototypes = _load(root / "model/event_prototypes.json")
        self.edge_by_id = {e["id"]: e for e in self.edges}
        self.skipped: list[str] = []

    def root(self, vid: str) -> str:
        while self.canon[vid] != vid:
            vid = self.canon[vid]
        return vid

    def comps(self, vid: str) -> list[str]:
        return self.var[vid].get("components") or []

    def uses_third(self, e: dict) -> bool:
        return any(end and "third" in (end.get("who") or "") for end in (e.get("from"), e.get("to")))

    def instances(self, e: dict, to_end: dict) -> list[tuple]:
        """回傳 (起點變數, 起點組成索引或 None 表示各組成平均, 終點變數, 終點組成索引)。"""
        f = e["from"]
        fv, tv = self.root(f["var"]), self.root(to_end["var"])
        fc, tc = self.comps(fv), self.comps(tv)
        f_comp, t_comp = f.get("component"), to_end.get("component")
        if fc and tc and f_comp == "*" and t_comp == "*" and len(fc) == len(tc):
            return [(fv, k, tv, k) for k in range(len(fc))]
        f_idx = [fc.index(f_comp)] if f_comp in fc else [None]
        t_idx = [tc.index(t_comp)] if t_comp in tc else list(range(len(tc) or 1))
        return [(fv, a, tv, b) for a in f_idx for b in t_idx]


def _draw(rng, bounds, log=False):
    lo, hi = bounds
    if lo == hi:
        return float(lo)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log else float(rng.uniform(lo, hi))


def _gain_bounds(e: dict):
    g = DEFAULTS["gain"]
    if e.get("strength_class"):
        return g["by_strength"][e["strength_class"]]
    if e.get("evidence") == "D":
        return g["evidence_D"]
    return g["unknown_strength_by_dispute"][e.get("dispute") or "null"]


class Universe:
    """一個宇宙：抽選一次參數，然後逐季推演。"""

    def __init__(self, cat: Catalog, n: int, seed: int):
        self.cat, self.n = cat, n
        self.rng = np.random.default_rng(seed)
        rng, d = self.rng, DEFAULTS
        self.off_diag = ~np.eye(n, dtype=bool)
        self.x: dict[str, np.ndarray] = {}
        for vid in cat.ids:
            v = cat.var[vid]
            k = len(cat.comps(vid)) or 1
            shape = {"world": (k,), "country": (k, n), "pair": (k, n, n)}[v.get("scope", "country")]
            x = np.clip(d["init"]["center"] + rng.uniform(-d["init"]["spread"], d["init"]["spread"], shape), 0, 1)
            self.x[vid] = self._symmetrize(vid, x)
        self.x0 = {vid: x.copy() for vid, x in self.x.items()}
        # 每條邊抽選一次參數
        self.params: dict[str, dict] = {}
        for e in cat.edges:
            if not e.get("from") or cat.uses_third(e) or e["from"].get("var") not in cat.var:
                cat.skipped.append(e["id"]) if e["id"] not in cat.skipped else None
                continue
            side = e.get("threshold_side")
            sign = {"+": 1.0, "-": -1.0}.get(e.get("sign"))
            if sign is None:  # 方向依對象而定：每個國家各抽一次
                sign = rng.choice([-1.0, 1.0], size=(n, 1))
            self.params[e["id"]] = {
                "sign": sign,
                "gain": _draw(rng, _gain_bounds(e), log=True),
                "tau": _draw(rng, d["delay_quarters"][e.get("delay_class") or "same_quarter"]),
                "theta": _draw(rng, d["threshold"][side]) if side else None,
                "band": _draw(rng, d["threshold"]["hysteresis_band"]),
                "mod": _draw(rng, d["moderator_strength"]),
                "half": _draw(rng, d["depreciating"]["half"]),
                "recover": _draw(rng, d["depreciating"]["recover"]),
            }
        self.memory: dict[tuple, np.ndarray] = {}  # 延遲、遲滯與折舊的狀態
        self.q = 0
        self.extra: dict[str, np.ndarray] = {}   # 事件等外加的推力，由子類別填入
        self.stance: dict[str, np.ndarray] = {}  # 政策變數由決策設定的立場，由子類別填入
        # 固定週期的時鐘（例如選舉時鐘）：各國起點不同，之後依週期推進，不隨機漂移
        self.clock: dict[str, np.ndarray] = {}
        for vid, spec in d.get("clocks", {}).items():
            if vid in self.x:
                self.clock[vid] = rng.integers(0, spec["period_quarters"], self.x[vid].shape)
                self.x[vid] = (self.clock[vid] % spec["period_quarters"]) / spec["period_quarters"]
                self.x0[vid] = self.x[vid].copy()

    # ---- 取值與寫回 ----
    def _symmetrize(self, vid: str, x: np.ndarray) -> np.ndarray:
        v = self.cat.var[vid]
        if v.get("scope") == "pair" and v.get("pair_direction") != "directed":
            x = (x + np.swapaxes(x, 1, 2)) / 2
        return x

    def _source(self, vid: str, k, who: str) -> np.ndarray:
        """把起點的值放到「自己 i、對方 j」的 N×N 框架裡。"""
        arr = self.x[vid].mean(axis=0) if k is None else self.x[vid][k]
        scope, n = self.cat.var[vid].get("scope", "country"), self.n
        if scope == "world":
            return np.broadcast_to(arr, (n, n))
        if scope == "country":
            return np.broadcast_to(arr[None, :] if who == "other" else arr[:, None], (n, n))
        return arr.T if who == "other_to_self" else arr

    def _depends(self, vid: str, who: str) -> tuple[bool, bool]:
        scope = self.cat.var[vid].get("scope", "country")
        if scope == "world":
            return False, False
        if scope == "country":
            return who != "other", who == "other"
        return True, True

    def _aggregate(self, f: np.ndarray, axis: int, e: dict) -> np.ndarray:
        """把多個對象的影響合併成一個值（不含自己對自己）。"""
        masked = np.where(self.off_diag, f, 0.0)
        agg = e.get("agg") or "mean"
        if agg == "sum":
            return masked.sum(axis=axis)
        if agg == "max":
            pick = np.abs(masked).argmax(axis=axis)
            return np.take_along_axis(masked, np.expand_dims(pick, axis), axis).squeeze(axis)
        net = e.get("network")
        if agg == "weighted" and net in self.cat.var and self.cat.var[net].get("scope") == "pair":
            w = np.where(self.off_diag, self.x[self.cat.root(net)].mean(axis=0), 0.0)
            return (masked * w).sum(axis=axis) / np.maximum(w.sum(axis=axis), 1e-9)
        return masked.sum(axis=axis) / max(self.n - 1, 1)

    def _deliver(self, f: np.ndarray, e: dict, src_dep: tuple[bool, bool], to_end: dict, tv: str):
        scope, who = self.cat.var[tv].get("scope", "country"), to_end.get("who") or "self"
        dep_i, dep_j = src_dep
        if scope == "pair":
            if who in SYMMETRIC_WHO or self.cat.var[tv].get("pair_direction") != "directed":
                return (f + f.T) / 2
            return f.T if who == "other_to_self" else f
        if scope == "country":
            if who == "other":
                return self._aggregate(f, 0, e) if dep_i else f[0, :]
            return self._aggregate(f, 1, e) if dep_j else f[:, 0]
        if dep_i and dep_j:
            value = f[self.off_diag]
        else:
            value = f[:, 0] if dep_i else f[0, :] if dep_j else f[:1, 0]
        return value.sum() if e.get("agg") == "sum" else value.mean()

    # ---- 形狀與延遲 ----
    def _shaped(self, key: tuple, e: dict, p: dict, x: np.ndarray) -> np.ndarray:
        shape, dev = e.get("shape_type"), x - 0.5
        if shape == "diminishing":
            u = 0.5 * np.sign(dev) * np.sqrt(np.abs(2 * dev))
        elif shape == "increasing":
            u = 0.5 * np.sign(dev) * (2 * dev) ** 2
        elif shape in ("threshold", "hysteresis") and p["theta"] is not None:
            theta, above = p["theta"], e.get("threshold_side") == "above"
            active = x > theta if above else x < theta
            if shape == "hysteresis":  # 越過門檻後，要退回更多才解除
                latch = self.memory.get(key + ("latch",), np.zeros_like(active))
                release = x < theta - p["band"] if above else x > theta + p["band"]
                active = (latch | active) & ~release
                self.memory[key + ("latch",)] = active
            span = (1 - theta) if above else theta
            u = np.where(active, 0.5 * (x - theta) / span, 0.0)
        elif shape == "depreciating":  # 每用一次，效果就打折，之後慢慢恢復
            used = self.memory.get(key + ("used",), np.zeros_like(x))
            u = dev / (1 + used / p["half"])
            self.memory[key + ("used",)] = (used + 2 * np.maximum(dev, 0)) * (1 - p["recover"])
        else:
            u = dev
        if p["tau"] >= 1:  # 一階延遲
            prev = self.memory.get(key + ("delay",), np.zeros_like(u))
            u = prev + (u - prev) / p["tau"]
            self.memory[key + ("delay",)] = u
        return u

    def hold(self, vid: str, value: float):
        """把一個變數壓在指定的值（衝擊測試用）。每國變數只壓第一個國家，每對國家只壓第一對。"""
        x = self.x[self.cat.root(vid)]
        if x.ndim == 1:
            x[:] = value
        elif x.ndim == 2:
            x[:, 0] = value
        else:
            x[:, 0, 1] = x[:, 1, 0] = value

    # ---- 推演一季 ----
    def step(self):
        cat, d, n = self.cat, DEFAULTS, self.n
        push = {vid: np.zeros_like(x) for vid, x in self.x.items()}
        moved = {vid: np.zeros_like(x) for vid, x in self.x.items()}
        # 先算調節邊：每條被調節的邊得到一個乘數
        factor: dict[str, np.ndarray] = {}
        for e in cat.edges:
            p = self.params.get(e["id"])
            if p is None or e.get("role") != "moderator" or e.get("moderates") not in self.params:
                continue
            fv, who = cat.root(e["from"]["var"]), e["from"].get("who") or "self"
            comp = e["from"].get("component")
            k = cat.comps(fv).index(comp) if comp in cat.comps(fv) else None
            u = self._shaped((e["id"], "m"), e, p, self._source(fv, k, who))
            m = np.clip(1 + p["mod"] * p["sign"] * 2 * u, 0.0, 2.0)
            factor[e["moderates"]] = factor.get(e["moderates"], 1.0) * m
        for e in cat.edges:
            p = self.params.get(e["id"])
            if p is None or e.get("role") != "direct" or not e.get("to") or e["to"].get("var") not in cat.var:
                continue
            who = e["from"].get("who") or "self"
            for idx, (fv, fk, tv, tk) in enumerate(cat.instances(e, e["to"])):
                src = self._source(fv, fk, who)
                dep = self._depends(fv, who)
                if e.get("transfer") and cat.var[fv].get("scope") == cat.var[tv].get("scope") == "country":
                    amount = d["transfer_rate"] * p["gain"] * self.x[fv][fk if fk is not None else 0]
                    moved[fv][fk if fk is not None else 0] -= amount
                    moved[tv][tk] += amount
                    continue
                u = self._shaped((e["id"], idx), e, p, src)
                f = p["sign"] * p["gain"] * u * factor.get(e["id"], 1.0)
                push[tv][tk] += self._deliver(np.broadcast_to(f, (n, n)), e, dep, e["to"], tv)
        self.q += 1
        for vid, arr in self.extra.items():
            push[vid] = push[vid] + arr
        for vid, x in self.x.items():
            v = cat.var[vid]
            kind, tier = v.get("kind") or "aux", v.get("tier") or "mid"
            noise = self.rng.normal(0.0, d["noise_by_tier"][tier], x.shape)
            if vid in self.clock:
                period = d["clocks"][vid]["period_quarters"]
                x = ((self.clock[vid] + self.q) % period) / period
            elif kind == "stock":
                inflow = push[vid]
                room = np.where(inflow > 0, np.minimum(1, 2 * (1 - x)), np.minimum(1, 2 * x))  # 靠近上下限時變慢
                x = x + d["stock_rate_by_tier"][tier] * inflow * room + moved[vid]
                x = x - d["stock_reversion_by_tier"][tier] * (x - self.x0[vid]) + noise
            elif kind == "exog":
                x = x - 0.1 * (x - self.x0[vid]) + 3 * noise
            else:
                target = np.clip(self.stance.get(vid, self.x0[vid]) + 0.5 * np.tanh(push[vid]), 0, 1)
                x = x + d["level_speed_by_tier"][tier] * (target - x) + noise
            self.x[vid] = self._symmetrize(vid, np.clip(x, 0, 1))

    def snapshot(self) -> np.ndarray:
        """所有變數的值排成一列（每對國家的變數不含自己對自己）。"""
        parts = []
        for vid in self.cat.ids:
            x = self.x[vid]
            parts.append(x[:, self.off_diag].ravel() if x.ndim == 3 else x.ravel())
        return np.concatenate(parts)

    def labels(self) -> list[str]:
        out = []
        for vid in self.cat.ids:
            x = self.x[vid]
            size = x[:, self.off_diag].size if x.ndim == 3 else x.size
            out += [vid] * size
        return out


def run(root: Path, countries: int, quarters: int, universes: int, seed: int, make=None) -> dict:
    make = make or Universe
    cat = Catalog(root)
    finals, drifts, saturated, still_moving, digests = [], [], [], [], []
    ranges = None
    for u in range(universes):
        uni = make(cat, countries, seed + u)
        history = [uni.snapshot()]
        for _ in range(quarters):
            uni.step()
            history.append(uni.snapshot())
        h = np.array(history)
        finals.append(h[-1])
        drifts.append(h[-1] - h[0])
        saturated.append(float(((h[-1] < 0.02) | (h[-1] > 0.98)).mean()))
        still_moving.append(float(np.abs(h[-1] - h[-5]).mean()) if quarters >= 4 else 0.0)
        span = h.max(axis=0) - h.min(axis=0)
        ranges = span if ranges is None else ranges + span
        digests.append(hashlib.sha256(np.round(h, 12).tobytes()).hexdigest()[:16])
    labels = np.array(uni.labels())
    finals_arr = np.array(finals)
    spread = finals_arr.std(axis=0)  # 同一個位置在不同宇宙的差異
    pinned = ((finals_arr < 0.02) | (finals_arr > 0.98)).mean(axis=0)
    mean_range = ranges / universes
    names = {vid: cat.var[vid].get("name", vid) for vid in cat.ids}

    def by_var(values, reducer=np.mean):
        return {vid: float(reducer(values[labels == vid])) for vid in cat.ids}

    spread_v, pinned_v, range_v = by_var(spread), by_var(pinned), by_var(mean_range)
    top = lambda dct, k=10: [{"id": vid, "name": names[vid], "value": round(val, 3)}
                             for vid, val in sorted(dct.items(), key=lambda kv: -kv[1])[:k]]
    inert = sorted(vid for vid, val in range_v.items() if val < 0.12 and cat.var[vid].get("kind") != "exog")
    # 同一個種子重跑一次，確認結果完全相同
    again = make(Catalog(root), countries, seed)
    h2 = [again.snapshot()]
    for _ in range(quarters):
        again.step()
        h2.append(again.snapshot())
    repeatable = hashlib.sha256(np.round(np.array(h2), 12).tobytes()).hexdigest()[:16] == digests[0]
    return {
        "setup": {"countries": countries, "quarters": quarters, "universes": universes, "seed": seed,
                  "variables": len(cat.ids), "edges_used": len(Universe(cat, 2, 0).params),
                  "edges_skipped": sorted(set(cat.skipped)), "values_per_universe": int(labels.size)},
        "repeatable_with_same_seed": bool(repeatable),
        "distinct_universes": len(set(digests)),
        "saturated_share_at_end": {"median": round(float(np.median(saturated)), 4), "max": round(max(saturated), 4)},
        "mean_abs_change_last_year": round(float(np.mean(still_moving)), 4),
        "spread_across_universes": {"median": round(float(np.median(spread)), 4),
                                    "p90": round(float(np.quantile(spread, 0.9)), 4)},
        "change_from_start": {"mean_abs": round(float(np.abs(np.array(drifts)).mean()), 4),
                              "spread_across_universes_median": round(float(np.median(np.array(drifts).std(axis=0))), 4)},
        "most_divergent_variables": top(spread_v),
        "most_saturated_variables": [t for t in top(pinned_v) if t["value"] > 0],
        "most_active_variables": top(range_v),
        "barely_moving_variables": [{"id": vid, "name": names[vid]} for vid in inert],
    }


def shock_test(root: Path, countries: int, quarters: int, universes: int, seed: int,
               vid: str, value: float, start: int, duration: int, make=None) -> dict:
    """衝擊測試：同一個宇宙跑兩次（同樣的抽選與同樣的隨機擾動），只差有沒有衝擊，比較差異。"""
    make = make or Universe
    cat = Catalog(root)
    peaks, when = [], []
    for u in range(universes):
        runs = []
        for shocked in (False, True):
            uni = make(cat, countries, seed + u)
            hist = [uni.snapshot()]
            for q in range(quarters):
                uni.step()
                if shocked and start <= q < start + duration:
                    uni.hold(vid, value)
                hist.append(uni.snapshot())
            runs.append(np.array(hist))
        labels = np.array(uni.labels())
        diff = runs[1] - runs[0]
        peak_u, when_u = {}, {}
        for v in cat.ids:
            block = diff[:, labels == v]
            series = block[:, np.abs(block).max(axis=0).argmax()]  # 取這個變數受影響最大的那個位置（國家或國家對）
            t = int(np.abs(series).argmax())
            peak_u[v], when_u[v] = float(series[t]), t
        peaks.append(peak_u)
        when.append(when_u)
    names = {v: cat.var[v].get("name", v) for v in cat.ids}
    target = cat.root(vid)
    rows = []
    for v in cat.ids:
        vals = np.array([pk[v] for pk in peaks])
        if v == target or np.abs(vals).mean() < 0.005:
            continue
        rows.append({"id": v, "name": names[v], "mean_peak": round(float(vals.mean()), 4),
                     "mean_abs_peak": round(float(np.abs(vals).mean()), 4),
                     "share_up": round(float((vals > 0).mean()), 2),
                     "median_peak_quarter": int(np.median([w[v] for w in when])) - start})
    rows.sort(key=lambda r: -r["mean_abs_peak"])
    mixed = [r for r in rows if 0.2 <= r["share_up"] <= 0.8]
    return {"shock": {"variable": target, "name": names[target], "value": value, "start": start, "duration": duration},
            "setup": {"countries": countries, "quarters": quarters, "universes": universes, "seed": seed},
            "responding_variables": len(rows), "variables_total": len(cat.ids),
            "direction_differs_across_universes": len(mixed), "responses": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="只靠方向與等級試跑世界模型的因果圖")
    parser.add_argument("--shock", default=None, help="衝擊測試，寫法：變數代號=數值@開始季+持續季，例如 v_trade_07=0.1@4+4")
    parser.add_argument("root", type=Path)
    parser.add_argument("--countries", type=int, default=10)
    parser.add_argument("--quarters", type=int, default=32)
    parser.add_argument("--universes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.shock:
        vid, rest = args.shock.split("=")
        value, rest = rest.split("@")
        start, duration = rest.split("+")
        report = shock_test(args.root, args.countries, args.quarters, args.universes, args.seed,
                            vid, float(value), int(start), int(duration))
        if args.json:
            args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        sh = report["shock"]
        print(f"衝擊：第 {sh['start']} 季起把「{sh['name']}」壓在 {sh['value']}，持續 {sh['duration']} 季；"
              f"{report['setup']['universes']} 個宇宙，每個宇宙比較有衝擊與沒有衝擊")
        print(f"有反應的變數：{report['responding_variables']} / {report['variables_total']}；"
              f"其中反應方向因宇宙而異的：{report['direction_differs_across_universes']}")
        for r in report["responses"][:20]:
            arrow = "上升" if r["share_up"] > 0.8 else "下降" if r["share_up"] < 0.2 else "方向不一"
            print(f"  - {r['name']}（{r['id']}）：{arrow}，平均峰值 {r['mean_peak']:+.3f}，"
                  f"{r['share_up']:.0%} 的宇宙上升，峰值約在衝擊後第 {r['median_peak_quarter']} 季")
        return 0
    report = run(args.root, args.countries, args.quarters, args.universes, args.seed)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    s = report["setup"]
    print(f"{s['universes']} 個宇宙、{s['countries']} 國、{s['quarters']} 季；變數 {s['variables']}，"
          f"使用的邊 {s['edges_used']}，略過 {len(s['edges_skipped'])}；每個宇宙 {s['values_per_universe']} 個數值")
    print(f"同一個種子重跑結果相同：{'是' if report['repeatable_with_same_seed'] else '否'}；"
          f"互不相同的宇宙：{report['distinct_universes']}")
    sat = report["saturated_share_at_end"]
    print(f"期末卡在上下限的比例：中位數 {sat['median']:.1%}，最高 {sat['max']:.1%}")
    print(f"最後一年平均每個數值的變動：{report['mean_abs_change_last_year']}")
    sp = report["spread_across_universes"]
    print(f"不同宇宙期末數值的標準差：中位數 {sp['median']}，第 90 百分位 {sp['p90']}")
    for title, key in (("各宇宙差異最大的變數", "most_divergent_variables"),
                       ("最常卡在上下限的變數", "most_saturated_variables"),
                       ("變動幅度最大的變數", "most_active_variables")):
        print(f"\n{title}")
        for t in report[key]:
            print(f"  - {t['name']}（{t['id']}）：{t['value']}")
    print(f"\n幾乎不動的變數（{len(report['barely_moving_variables'])}）："
          + "、".join(t["name"] for t in report["barely_moving_variables"][:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

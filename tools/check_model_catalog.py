"""檢查世界系統模型的結構化資料（目錄與因果圖層級），不需要任何模型數值。

用法：
    python tools/check_model_catalog.py <資料夾> [--json 報告.json] [--max-len 6]

資料夾需含 model/variables.json、model/relations.json，以及（若已拆解）
model/edges.json、model/candidate_variables.json。

這是驗證用工具：只讀取、不修改資料。

讀法（與世界系統模型工作串 2026-12-25 對齊的提案）：
- 端點是「變數、組成、對象」。對象 who：每國變數用 self、other、third；
  每對國家變數用 self_to_other 這類寫法，對稱的用 pair。世界變數不看 who。
- 組成 component：「*」表示逐組成對應，null 表示總量。組成合計為整體的變數
  （components_type 為 partition）在找迴路時視為一個節點；各自獨立的量（group）
  則每個組成是一個節點。
- same_as 標示的變數視為同一個。
- 找迴路時把每條邊展開到兩個國家（甲、乙）上，才能看出「一方擴軍、對方跟進」
  這類跨國迴路。涉及第三國的邊不納入迴路分析。
- 調節邊的 sign：+ 放大、- 減弱被調節的邊；它對終點的作用方向是兩者相乘，
  前提是被調節邊的起點為正值（指標用 0 到 1 的刻度）。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SIGNS = {"+": 1, "-": -1}
ROLES = {"direct", "moderator"}
DELAYS = {"same_quarter", "quarters", "years"}
SHAPES = {"linear", "diminishing", "threshold", "increasing", "depreciating", "hysteresis", None}
STRENGTHS = {"weak", "medium", "strong", None}
KINDS = {"stock", "flow", "aux", "policy", "exog"}
TIERS = {"fast", "mid", "slow"}
AGGS = {"sum", "mean", "max", "weighted", None}
PARTIES = ("self", "other", "third")
COUNTRY_WHO = set(PARTIES)
PAIR_DIRECTED_WHO = {f"{a}_to_{b}" for a in PARTIES for b in PARTIES if a != b}
PAIR_SYMMETRIC_WHO = {"pair", "pair_self_third", "pair_other_third"}
SLOT_NAME = {"A": "甲國", "B": "乙國", "A>B": "甲對乙", "B>A": "乙對甲", "A|B": "甲乙之間", "W": ""}


def load(path: Path) -> list[dict]:
    """讀取 JSON；檔案不存在時回傳空清單。"""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):  # 容許外層包一層說明
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
        return []
    return data


def find_cycles(adj: dict, max_len: int, limit: int) -> tuple[list[list], bool]:
    """列出長度不超過 max_len 的基本迴路。每個迴路只從排序最小的節點出發一次。"""
    order = {n: i for i, n in enumerate(sorted(adj, key=str))}
    cycles: list[list] = []

    def walk(start, cur, path, seen):
        for nxt, arc in adj.get(cur, ()):
            if len(cycles) >= limit:
                return
            if nxt == start:
                cycles.append(path + [arc])
            elif nxt not in seen and order[nxt] > order[start] and len(path) + 1 < max_len:
                walk(start, nxt, path + [arc], seen | {nxt})

    for start in order:
        walk(start, start, [], {start})
    return cycles, len(cycles) >= limit


def check(root: Path, max_len: int = 6, limit: int = 20000) -> dict:
    variables = load(root / "model/variables.json")
    candidates = load(root / "model/candidate_variables.json")
    relations = load(root / "model/relations.json")
    edges = load(root / "model/edges.json")

    var_by_id = {v["id"]: v for v in variables}
    for c in candidates:
        var_by_id.setdefault(c["id"], {**c, "_candidate": True})
    edge_by_id = {e["id"]: e for e in edges}
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    # 同一個量的變數合併成一個代表代號
    canon = {vid: vid for vid in var_by_id}

    def root_of(vid):
        while canon[vid] != vid:
            vid = canon[vid]
        return vid

    for v in var_by_id.values():
        other = v.get("same_as")
        if not other:
            continue
        if other not in var_by_id:
            errors.append(f"{v['id']}：same_as 指到不存在的變數 {other}")
            continue
        a, b = sorted((root_of(v["id"]), root_of(other)))
        canon[b] = a
    names = {k: v.get("name", k) for k, v in var_by_id.items()}

    def comps_of(vid):
        return var_by_id[vid].get("components") or []

    # 一、欄位與引用
    third_edges: list[str] = []
    for e in edges:
        eid = e.get("id")
        sign_ok = e.get("sign") in SIGNS or (e.get("sign") is None and e.get("sign_note"))
        if not sign_ok:
            errors.append(f"{eid}：sign 必須是 + 或 -（方向依對象而定時填 null 並寫 sign_note）")
        elif e.get("sign") is None:
            notes.append(f"{eid}：方向依對象而定，不計入迴路的增強或抑制判斷")
        for field, allowed, text in (("role", ROLES, "role 必須是 direct 或 moderator"),
                                     ("delay_class", DELAYS, "delay_class 不在允許值內"),
                                     ("shape_type", SHAPES, "shape_type 不在允許值內"),
                                     ("strength_class", STRENGTHS, "strength_class 不在允許值內"),
                                     ("agg", AGGS, "agg 不在允許值內")):
            if e.get(field) not in allowed:
                errors.append(f"{eid}：{text}")
        if e.get("role") == "moderator":
            if e.get("moderates") not in edge_by_id:
                errors.append(f"{eid}：moderates 指到不存在的邊")
            if e.get("to") is not None:
                warnings.append(f"{eid}：調節邊的 to 應為 null")
        elif e.get("to") is None:
            errors.append(f"{eid}：direct 邊缺少 to")
        for side in ("from", "to"):
            end = e.get(side)
            if end is None:
                continue
            var, comp, who = end.get("var"), end.get("component"), end.get("who") or "self"
            v = var_by_id.get(var)
            if v is None:
                errors.append(f"{eid}：{side} 的變數 {var} 不存在")
                continue
            comps = comps_of(var)
            if comp not in (None, "*") and comp not in comps:
                errors.append(f"{eid}：{side} 的組成「{comp}」不在 {var} 的 components 內")
            if comp == "*" and not comps:
                errors.append(f"{eid}：{side} 寫了「*」但 {var} 沒有 components")
            if comp is None and comps and v.get("components_type") == "group":
                warnings.append(f"{eid}：{side} 指到 {names[var]}（各組成是獨立的量）但沒有指定組成")
            if comps and v.get("components_type") not in ("partition", "group"):
                warnings.append(f"{var}：有 components 但未填 components_type")
            if v.get("kind") not in KINDS:
                warnings.append(f"{eid}：{side} 的變數 {var} 尚未填 kind")
            scope = v.get("scope")
            if scope == "country" and who not in COUNTRY_WHO:
                errors.append(f"{eid}：{side} 是每國變數，who 應為 self、other 或 third（目前是 {who}）")
            elif scope == "pair":
                directed = v.get("pair_direction") == "directed"
                if who not in PAIR_DIRECTED_WHO | PAIR_SYMMETRIC_WHO:
                    errors.append(f"{eid}：{side} 是每對國家變數，who 寫法不正確（目前是 {who}）")
                elif directed and who in PAIR_SYMMETRIC_WHO:
                    warnings.append(f"{eid}：{side} 的 {names[var]} 有方向性，卻寫成 {who}，未指明誰對誰")
                elif not directed and who in PAIR_DIRECTED_WHO:
                    warnings.append(f"{eid}：{side} 的 {names[var]} 是對稱的，who 應寫 pair")
            if "third" in who:
                third_edges.append(eid)
        if e.get("role") == "direct" and e.get("from") and e.get("to"):
            fc, tc = e["from"].get("component"), e["to"].get("component")
            fv, tv = e["from"].get("var"), e["to"].get("var")
            if fc == "*" and tc == "*" and fv in var_by_id and tv in var_by_id and comps_of(fv) != comps_of(tv):
                errors.append(f"{eid}：兩端都寫「*」但兩個變數的 components 不相同，無法逐組成對應")
        if e.get("shape_type") in ("threshold", "hysteresis") and not e.get("threshold_side"):
            notes.append(f"{eid}：門檻形狀未標示在門檻哪一側生效（threshold_side）")
    third_edges = sorted(set(third_edges))

    # 二、路徑與邊的一致性
    with_edges = [r for r in relations if r.get("edges")]
    unsplit = [r["id"] for r in relations if not r.get("edges")]
    for r in with_edges:
        steps = []
        for eid in r["edges"]:
            e = edge_by_id.get(eid)
            if e is None:
                errors.append(f"{r['id']}：edges 列出不存在的邊 {eid}")
            elif e.get("path_id") != r["id"]:
                errors.append(f"{eid}：path_id 與所屬路徑 {r['id']} 不一致")
            else:
                steps.append(e.get("step"))
        if sorted(steps) != list(range(1, len(steps) + 1)):
            warnings.append(f"{r['id']}：step 不是從 1 開始的連續編號")
    for e in edges:
        if e.get("path_id") not in {r["id"] for r in relations}:
            errors.append(f"{e['id']}：path_id 指到不存在的路徑")

    # 三、範圍跨越、需要匯總卻未標示方式的邊、流向政策變數的邊
    scope_cross: Counter = Counter()
    into_policy: list[str] = []
    agg_missing: list[str] = []
    for e in edges:
        f, t = e.get("from"), e.get("to")
        if not (f and t and f.get("var") in var_by_id and t.get("var") in var_by_id):
            continue
        fv, tv = var_by_id[f["var"]], var_by_id[t["var"]]
        fs, ts = fv.get("scope"), tv.get("scope")
        if fs != ts:
            scope_cross[f"{fs}→{ts}"] += 1
        fw, tw = f.get("who") or "self", t.get("who") or "self"
        many_to_one = (ts == "world" and fs != "world") or (ts == "country" and tw == "self" and fw != "self" and fs != "world")
        if many_to_one and not e.get("agg"):
            agg_missing.append(e["id"])
        if tv.get("kind") == "policy":
            into_policy.append(e["id"])

    # 四、展開到兩個國家後找迴路
    def slot(vid: str, who: str, s: str, o: str) -> str | None:
        scope = var_by_id[vid].get("scope")
        if scope == "world":
            return "W"
        if "third" in who:
            return None
        if scope == "country":
            return {"self": s, "other": o}.get(who)
        if var_by_id[vid].get("pair_direction") != "directed" or who in PAIR_SYMMETRIC_WHO:
            return "A|B"
        return {"self_to_other": f"{s}>{o}", "other_to_self": f"{o}>{s}"}.get(who)

    def nodes_of(end: dict, s: str, o: str) -> list[tuple]:
        vid = end.get("var")
        if vid not in var_by_id:
            return []
        sl = slot(vid, end.get("who") or "self", s, o)
        if sl is None:
            return []
        comps, comp = comps_of(vid), end.get("component")
        if not comps or var_by_id[vid].get("components_type") != "group":
            return [(root_of(vid), None, sl)]  # 合計為整體的變數視為一個節點
        return [(root_of(vid), c, sl) for c in (comps if comp in (None, "*") else [comp])]

    def arcs(e: dict, s: str, o: str, to_end: dict) -> list[tuple]:
        fn, tn = nodes_of(e["from"], s, o), nodes_of(to_end, s, o)
        if e["from"].get("component") == "*" and to_end.get("component") == "*" and len(fn) == len(tn):
            return list(zip(fn, tn))
        return [(a, b) for a in fn for b in tn]

    adj: dict = defaultdict(list)
    for e in edges:
        if not e.get("from") or e["id"] in third_edges:
            continue
        target_edge = e if e.get("role") == "direct" else edge_by_id.get(e.get("moderates"))
        if not target_edge or not target_edge.get("to") or target_edge["id"] in third_edges:
            continue
        sign = SIGNS.get(e.get("sign"))
        if e.get("role") == "moderator" and sign is not None:
            base = SIGNS.get(target_edge.get("sign"))
            sign = None if base is None else sign * base
        for s, o in (("A", "B"), ("B", "A")):
            for a, b in arcs(e, s, o, target_edge["to"]):
                adj[a].append((b, {"edge": e, "orient": s, "from": a, "sign": sign}))
    for targets in list(adj.values()):
        for b, _ in targets:
            adj.setdefault(b, [])

    def show(n: tuple) -> str:
        vid, comp, sl = n
        text = names.get(vid, vid) + (f"〔{comp}〕" if comp else "")
        return f"{SLOT_NAME[sl]}的{text}" if SLOT_NAME[sl] else text

    flip = {"A": "B", "B": "A"}

    def describe(raw_cycles: list[list]) -> list[dict]:
        """去掉甲乙對調後相同的迴路，並判斷增強或抑制。"""
        seen_keys: set = set()
        found: list[dict] = []
        for cycle in raw_cycles:
            key_a = tuple(sorted((a["edge"]["id"], a["orient"], str(a["from"][1])) for a in cycle))
            key_b = tuple(sorted((a["edge"]["id"], flip[a["orient"]], str(a["from"][1])) for a in cycle))
            key = min(key_a, key_b)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            signs = [a["sign"] for a in cycle]
            polarity = None if None in signs else (1 if signs.count(-1) % 2 == 0 else -1)
            slots = {a["from"][2] for a in cycle}
            delays = {a["edge"].get("delay_class") for a in cycle}
            found.append({
                "edges": [a["edge"]["id"] for a in cycle],
                "nodes": [show(a["from"]) for a in cycle],
                "type": {1: "增強", -1: "抑制", None: "方向不定"}[polarity],
                "scope": "跨國" if len(slots - {"W"}) > 1 else "單一國家",
                "via_moderator": any(a["edge"].get("role") == "moderator" for a in cycle),
                "has_delay": bool(delays & {"quarters", "years"}),
                "paths": sorted({a["edge"].get("path_id") for a in cycle}),
                "signs": [a["sign"] for a in cycle],
                "delays": [a["edge"].get("delay_class") for a in cycle],
                "evidence": [a["edge"].get("evidence") for a in cycle],
            })
        return found

    raw_cycles, truncated = find_cycles(adj, max_len, limit)
    loops = describe(raw_cycles)
    # 只有一條邊就回到自己的，不是迴路：可能是整體內各組成互相排擠，或變數對自身成長的調節
    self_effects = sorted({l["edges"][0] for l in loops if len(l["edges"]) == 1})
    loops = [l for l in loops if len(l["edges"]) > 1]
    loops.sort(key=lambda l: (len(l["edges"]), l["via_moderator"], l["edges"]))

    # 四之二、文件記載的迴路（model/loops.json）在邊上是否封閉、性質是否一致
    documented = []
    relation_ids = {r["id"] for r in relations}
    for d in load(root / "model/loops.json"):
        rels = [r for r in (d.get("relations") or [])]
        entry = {"id": d.get("id"), "name": d.get("name"), "documented_type": d.get("type"),
                 "relations": rels, "closed": False, "found_types": [], "match": None,
                 "paths_in_cycles": [], "paths_not_in_cycles": [], "dead_ends": [], "no_cause": [], "example": None}
        missing = [r for r in rels if r not in relation_ids]
        if missing:
            errors.append(f"{d.get('id')}：relations 指到不存在的路徑 {missing}")
        if not rels:
            entry["match"] = "未對應路徑"
            documented.append(entry)
            continue
        sub: dict = defaultdict(list)
        for a, targets in adj.items():
            for b, arc in targets:
                if arc["edge"].get("path_id") in rels:
                    sub[a].append((b, arc))
        for targets in list(sub.values()):
            for b, _ in targets:
                sub.setdefault(b, [])
        found = [c for c in describe(find_cycles(sub, 12, 2000)[0]) if len(c["edges"]) > 1]
        used = sorted({p for c in found for p in c["paths"]})
        entry["closed"] = bool(found)
        entry["found_types"] = sorted({c["type"] for c in found})
        entry["paths_in_cycles"] = used
        entry["paths_not_in_cycles"] = [r for r in rels if r not in used]
        if found:
            # 文件用「調節」稱呼會自我修正的迴路，本工具稱為「抑制」（「調節」在這裡專指調節邊）
            text = d.get("type") or ""
            want = {"增強"} if "增強" in text else {"抑制"} if any(w in text for w in ("調節", "抑制", "平衡")) else set()
            hit = [c for c in found if c["type"] in want]
            entry["match"] = "一致" if hit else "性質不同" if want else "已封閉，文件未標示增強或抑制"
            # 同一組路徑同時形成相反性質的迴路時另外標示，實際走向要等有強度後才知道哪一個主導
            entry["mixed"] = bool(hit) and len(entry["found_types"]) > 1
            best = max(hit or found, key=lambda c: (len(c["paths"]), -len(c["edges"])))
            entry["example"] = " → ".join(best["nodes"])
        else:
            # 文件標為 chain 的是單向的連鎖，本來就不回到起點
            entry["match"] = "鏈狀，不要求封閉" if d.get("structure") == "chain" else "未封閉"
            has_in = {b for targets in sub.values() for b, _ in targets}
            # 只看甲國這一側，避免甲乙對調後重複
            entry["dead_ends"] = sorted({show(n) for n, targets in sub.items() if not targets and "B" not in n[2][:1]})
            entry["no_cause"] = sorted({show(n) for n in sub if n not in has_in and "B" not in n[2][:1]})
        documented.append(entry)

    # 五、已拆解的子系統裡，沒有被任何邊用到的變數（same_as 的變數合併計算）
    touched: dict = defaultdict(lambda: [0, 0])  # 代表代號 → [流入數, 流出數]
    for e in edges:
        f, t = e.get("from"), e.get("to")
        if f and f.get("var") in canon:
            touched[root_of(f["var"])][1] += 1
        if t and t.get("var") in canon:
            touched[root_of(t["var"])][0] += 1
        if e.get("role") == "moderator" and e.get("moderates") in edge_by_id:
            pass  # 調節邊只算起點的流出
    done_subsystems = {r["subsystem"] for r in with_edges}
    isolated, no_in, no_out = [], [], []
    for v in variables:
        if v.get("subsystem") not in done_subsystems:
            continue
        ins, outs = touched.get(root_of(v["id"]), [0, 0])
        if not ins and not outs:
            isolated.append(f"{v['id']} {v['name']}")
        elif not ins and v.get("kind") not in ("policy", "exog"):
            no_in.append(f"{v['id']} {v['name']}")
        elif not outs:
            no_out.append(f"{v['id']} {v['name']}")

    # 六、成熟度
    maturity = {
        "variables": len(variables),
        "candidate_variables": len(candidates),
        "variables_with_kind_and_tier": sum(1 for v in variables if v.get("kind") in KINDS and v.get("tier") in TIERS),
        "relations": len(relations),
        "relations_split_into_edges": len(with_edges),
        "relations_not_split": unsplit,
        "edges": len(edges),
        "edges_moderator": sum(1 for e in edges if e.get("role") == "moderator"),
        "edges_with_strength_class": sum(1 for e in edges if e.get("strength_class")),
        "edges_with_dispute": sum(1 for e in edges if e.get("dispute")),
        "subsystems_split": sorted(done_subsystems),
    }
    loop_summary = Counter((l["scope"], l["type"], "經由調節" if l["via_moderator"] else "直接") for l in loops)
    return {
        "maturity": maturity, "errors": errors, "warnings": sorted(set(warnings)), "notes": notes,
        "scope_crossings": dict(scope_cross), "edges_into_policy_variables": into_policy,
        "aggregation_unspecified": agg_missing, "third_country_edges": third_edges,
        "loop_search": {"max_len": max_len, "truncated": truncated, "count": len(loops),
                        "summary": {"、".join(k): n for k, n in sorted(loop_summary.items())}},
        "loops": loops, "documented_loops": documented, "self_effects": self_effects, "isolated_variables": isolated,
        "variables_without_inflow": no_in, "variables_without_outflow": no_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="檢查世界系統模型結構化資料的目錄與因果圖")
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path, default=None, help="另存完整報告")
    parser.add_argument("--max-len", type=int, default=6, help="迴路最多經過幾條邊（預設 6）")
    parser.add_argument("--show", type=int, default=25, help="畫面上列出幾個迴路（預設 25，由短到長）")
    args = parser.parse_args()
    report = check(args.root, max_len=args.max_len)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    m = report["maturity"]
    print(f"變數 {m['variables']}（另有候選 {m['candidate_variables']}），已填 kind 與 tier：{m['variables_with_kind_and_tier']}")
    print(f"因果路徑 {m['relations']}，已拆成邊：{m['relations_split_into_edges']}，未拆：{len(m['relations_not_split'])}")
    print(f"邊 {m['edges']}（調節 {m['edges_moderator']}），有強度等級：{m['edges_with_strength_class']}，"
          f"有爭議程度：{m['edges_with_dispute']}")
    print(f"已拆解的子系統（{len(m['subsystems_split'])}）：{'、'.join(m['subsystems_split']) or '無'}")
    for title, key in (("錯誤", "errors"), ("警告", "warnings"), ("提醒", "notes")):
        print(f"\n{title}（{len(report[key])}）")
        for line in report[key][:40]:
            print("  -", line)
        if len(report[key]) > 40:
            print(f"  （其餘 {len(report[key]) - 40} 筆見 --json 報告）")
    print(f"\n範圍跨越：{report['scope_crossings']}")
    print(f"流向政策變數的邊：{len(report['edges_into_policy_variables'])} 條")
    print(f"需要匯總但未標示 agg 的邊：{len(report['aggregation_unspecified'])} 條")
    print(f"涉及第三國、未納入迴路分析的邊：{len(report['third_country_edges'])} 條")
    print(f"作用回到同一個變數的邊（組成之間的排擠或自我調節，不算迴路）：{len(report['self_effects'])} 條")
    search = report["loop_search"]
    cut = "（已達上限，未列完）" if search["truncated"] else ""
    print(f"\n迴路：{search['count']} 個（展開到兩個國家，最多 {search['max_len']} 條邊）{cut}")
    for kind, count in search["summary"].items():
        print(f"  {kind}：{count}")
    for loop in report["loops"][:args.show]:
        tag = "，經由調節" if loop["via_moderator"] else ""
        delay = "，含延遲" if loop["has_delay"] else ""
        print(f"  - {loop['scope']}{loop['type']}迴路{tag}{delay}：{' → '.join(loop['nodes'])} → 回到起點")
    docs = report["documented_loops"]
    if docs:
        tally = Counter(d["match"] for d in docs)
        print(f"\n文件記載的迴路（{len(docs)}）：" + "、".join(f"{k} {n}" for k, n in tally.items()))
        for d in docs:
            line = f"  - {d['id']} {d['name']}（文件：{d['documented_type']}）：{d['match']}"
            if d.get("mixed"):
                line += "，但同一組路徑也形成相反性質的迴路"
            if d["match"] == "性質不同":
                line += f"，邊上算出的是{'、'.join(d['found_types'])}"
            if d["closed"] and d["paths_not_in_cycles"]:
                line += f"；未參與迴路的路徑 {'、'.join(d['paths_not_in_cycles'])}"
            if d["match"] == "未封閉":
                line += f"；終點沒有接回去：{'、'.join(d['dead_ends']) or '無'}；起點沒有來源：{'、'.join(d['no_cause']) or '無'}"
            print(line)
    for title, key in (("沒有任何邊用到的變數", "isolated_variables"),
                       ("沒有流入邊的變數（非政策、非外生）", "variables_without_inflow"),
                       ("沒有流出邊的變數", "variables_without_outflow")):
        print(f"\n{title}（{len(report[key])}）")
        for line in report[key]:
            print("  -", line)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

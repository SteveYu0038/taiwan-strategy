"""檢查世界系統模型的結構化資料（目錄與因果圖層級），不需要任何模型數值。

用法：
    python tools/check_model_catalog.py <資料夾> [--json 報告.json]

資料夾需含 model/variables.json、model/relations.json，以及（若已拆解）
model/edges.json、model/candidate_variables.json。

這是驗證用工具：只讀取、不修改資料。節點以「變數加組成」為單位。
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
SHAPES = {"diminishing", "threshold", "increasing", "hysteresis", None}
STRENGTHS = {"weak", "medium", "strong", None}
KINDS = {"stock", "flow", "aux", "policy", "exog"}
TIERS = {"fast", "mid", "slow"}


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


def node(end: dict | None) -> tuple[str, str | None] | None:
    return None if end is None else (end.get("var"), end.get("component"))


def label(n: tuple[str, str | None], names: dict[str, str]) -> str:
    var, comp = n
    return f"{names.get(var, var)}〔{comp}〕" if comp else names.get(var, var)


def find_cycles(adj: dict, limit: int = 200) -> list[list]:
    """列出所有基本迴路（圖很小，用深度優先即可）。每個迴路只從最小節點出發一次。"""
    order = {n: i for i, n in enumerate(sorted(adj, key=str))}
    cycles: list[list] = []

    def walk(start, cur, path, seen):
        for nxt, edge in adj.get(cur, []):
            if nxt == start:
                cycles.append(path + [edge])
            elif nxt not in seen and order.get(nxt, -1) > order[start] and len(cycles) < limit:
                walk(start, nxt, path + [edge], seen | {nxt})

    for start in order:
        walk(start, start, [], {start})
    return cycles


def check(root: Path) -> dict:
    variables = load(root / "model/variables.json")
    candidates = load(root / "model/candidate_variables.json")
    relations = load(root / "model/relations.json")
    edges = load(root / "model/edges.json")

    var_by_id = {v["id"]: v for v in variables}
    for c in candidates:
        var_by_id.setdefault(c["id"], {**c, "_candidate": True})
    names = {k: v.get("name", k) for k, v in var_by_id.items()}
    edge_by_id = {e["id"]: e for e in edges}
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    # 一、欄位與引用
    for e in edges:
        eid = e.get("id")
        if e.get("sign") not in SIGNS:
            errors.append(f"{eid}：sign 必須是 + 或 -")
        if e.get("role") not in ROLES:
            errors.append(f"{eid}：role 必須是 direct 或 moderator")
        if e.get("delay_class") not in DELAYS:
            errors.append(f"{eid}：delay_class 不在允許值內")
        if e.get("shape_type") not in SHAPES:
            errors.append(f"{eid}：shape_type 不在允許值內")
        if e.get("strength_class") not in STRENGTHS:
            errors.append(f"{eid}：strength_class 不在允許值內")
        if e.get("role") == "moderator":
            if e.get("moderates") not in edge_by_id:
                errors.append(f"{eid}：moderates 指到不存在的邊")
            if e.get("to") is not None:
                warnings.append(f"{eid}：調節邊的 to 應為 null")
        elif e.get("to") is None:
            errors.append(f"{eid}：direct 邊缺少 to")
        for side in ("from", "to"):
            n = node(e.get(side))
            if n is None:
                continue
            var, comp = n
            v = var_by_id.get(var)
            if v is None:
                errors.append(f"{eid}：{side} 的變數 {var} 不存在")
                continue
            comps = v.get("components") or []
            if comp is not None and comp not in comps:
                errors.append(f"{eid}：{side} 的組成「{comp}」不在 {var} 的 components 內")
            if comp is None and comps:
                warnings.append(f"{eid}：{side} 指到結構型變數 {names[var]} 但沒有指定組成")
            if v.get("kind") not in KINDS:
                warnings.append(f"{eid}：{side} 的變數 {var} 尚未填 kind")
        if e.get("shape_type") in ("threshold", "hysteresis") and not e.get("threshold_side"):
            notes.append(f"{eid}：門檻形狀未標示在門檻哪一側生效（threshold_side）")

    # 二、路徑與邊的一致性
    with_edges = [r for r in relations if r.get("edges")]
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

    # 三、範圍跨越與流向政策變數的邊
    scope_cross = Counter()
    into_policy = []
    for e in edges:
        f, t = node(e.get("from")), node(e.get("to"))
        if f and t and f[0] in var_by_id and t[0] in var_by_id:
            fs, ts = var_by_id[f[0]].get("scope"), var_by_id[t[0]].get("scope")
            if fs != ts:
                scope_cross[f"{fs}→{ts}"] += 1
                if ts == "world" and not e.get("agg"):
                    notes.append(f"{e['id']}：各國變數匯總成世界變數，未標示匯總方式（agg）")
            if var_by_id[t[0]].get("kind") == "policy":
                into_policy.append(e["id"])
            if f[0] == t[0]:
                notes.append(f"{e['id']}：同一變數內兩個組成之間的邊（{label(f, names)} → {label(t, names)}）")

    # 四、迴路與正負性（direct 邊；另列出含調節的迴路）
    adj = defaultdict(list)
    adj_mod = defaultdict(list)
    for e in edges:
        f, t = node(e.get("from")), node(e.get("to"))
        if e.get("role") == "direct" and f and t:
            adj[f].append((t, e))
            adj_mod[f].append((t, e))
        elif e.get("role") == "moderator" and f and e.get("moderates") in edge_by_id:
            target = node(edge_by_id[e["moderates"]].get("to"))
            if target:
                adj_mod[f].append((target, e))
    for a in (adj, adj_mod):
        for targets in list(a.values()):
            for t, _ in targets:
                a.setdefault(t, [])

    def describe(cycle):
        polarity = 1
        for e in cycle:
            polarity *= SIGNS.get(e.get("sign"), 1)
        has_mod = any(e.get("role") == "moderator" for e in cycle)
        delays = Counter(e.get("delay_class") for e in cycle)
        return {
            "edges": [e["id"] for e in cycle],
            "nodes": [label(node(e["from"]), names) for e in cycle],
            "type": "增強" if polarity > 0 else "抑制",
            "via_moderator": has_mod,
            "has_delay": bool(delays.get("quarters") or delays.get("years")),
        }

    loops = [describe(c) for c in find_cycles(adj)]
    seen = {tuple(sorted(l["edges"])) for l in loops}
    loops += [d for d in (describe(c) for c in find_cycles(adj_mod)) if tuple(sorted(d["edges"])) not in seen]

    # 五、已拆解的子系統裡，沒有被任何邊用到的變數
    touched = defaultdict(lambda: [0, 0])  # 變數 → [流入數, 流出數]
    for e in edges:
        f, t = node(e.get("from")), node(e.get("to"))
        if f:
            touched[f[0]][1] += 1
        if t:
            touched[t[0]][0] += 1
    done_subsystems = {r["subsystem"] for r in with_edges}
    isolated, no_in, no_out = [], [], []
    for v in variables:
        if v.get("subsystem") not in done_subsystems:
            continue
        ins, outs = touched.get(v["id"], [0, 0])
        if not ins and not outs:
            isolated.append(f"{v['id']} {v['name']}")
        elif not ins and v.get("kind") not in ("policy", "exog"):
            no_in.append(f"{v['id']} {v['name']}")
        elif not outs:
            no_out.append(f"{v['id']} {v['name']}")

    # 六、成熟度
    n_edges = len(edges)
    maturity = {
        "variables": len(variables),
        "candidate_variables": len(candidates),
        "variables_with_kind_and_tier": sum(1 for v in variables if v.get("kind") in KINDS and v.get("tier") in TIERS),
        "relations": len(relations),
        "relations_split_into_edges": len(with_edges),
        "edges": n_edges,
        "edges_with_strength_class": sum(1 for e in edges if e.get("strength_class")),
        "edges_with_dispute": sum(1 for e in edges if e.get("dispute")),
        "subsystems_split": sorted(done_subsystems),
    }
    return {
        "maturity": maturity, "errors": errors, "warnings": warnings, "notes": notes,
        "scope_crossings": dict(scope_cross), "edges_into_policy_variables": into_policy,
        "loops": loops, "isolated_variables": isolated,
        "variables_without_inflow": no_in, "variables_without_outflow": no_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="檢查世界系統模型結構化資料的目錄與因果圖")
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path, default=None, help="另存完整報告")
    args = parser.parse_args()
    report = check(args.root)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    m = report["maturity"]
    print(f"變數 {m['variables']}（另有候選 {m['candidate_variables']}），已填 kind 與 tier：{m['variables_with_kind_and_tier']}")
    print(f"因果路徑 {m['relations']}，已拆成邊：{m['relations_split_into_edges']}；邊 {m['edges']}，"
          f"有強度等級：{m['edges_with_strength_class']}，有爭議程度：{m['edges_with_dispute']}")
    print(f"已拆解的子系統：{'、'.join(m['subsystems_split']) or '無'}")
    for title, key in (("錯誤", "errors"), ("警告", "warnings"), ("提醒", "notes")):
        print(f"\n{title}（{len(report[key])}）")
        for line in report[key]:
            print("  -", line)
    print(f"\n範圍跨越：{report['scope_crossings']}")
    print(f"流向政策變數的邊：{report['edges_into_policy_variables']}")
    print(f"\n迴路（{len(report['loops'])}）")
    for loop in report["loops"]:
        tag = "（經由調節）" if loop["via_moderator"] else ""
        delay = "，含延遲" if loop["has_delay"] else ""
        print(f"  - {loop['type']}迴路{tag}{delay}：{' → '.join(loop['nodes'])} → 回到起點")
    for title, key in (("沒有任何邊用到的變數", "isolated_variables"),
                       ("沒有流入邊的變數（非政策、非外生）", "variables_without_inflow"),
                       ("沒有流出邊的變數", "variables_without_outflow")):
        print(f"\n{title}（{len(report[key])}）")
        for line in report[key]:
            print("  -", line)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

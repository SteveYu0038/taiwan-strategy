"""把因果圖中的迴路整理成給人閱讀的清單（Markdown），並試算每個迴路在不同宇宙的強弱。

用法：
    python tools/loop_list.py <資料夾> [--universes 500] [--out 清單.md]

清單分兩部分：世界系統模型文件已命名的迴路（model/loops.json），以及檢查工具另外
找到、尚未命名的候選迴路。強弱是試算：用分級試跑的預設範圍（設計假設）在每個宇宙
抽選各連結的強度，算出「繞一圈後剩下多少」。這是驗證用工具，數值不是定案。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reference.refmodel.qualrun import DEFAULTS, Catalog, Universe  # noqa: E402
from tools.check_model_catalog import check, load  # noqa: E402

DELAY_TEXT = {"same_quarter": "當季", "quarters": "數季", "years": "數年"}


def sentence(loop: dict) -> str:
    """把迴路寫成一句話：從第一個變數上升開始，沿著方向一路推回起點。"""
    nodes, signs = loop["nodes"], loop["signs"]
    direction, parts = 1, [f"{nodes[0]}上升"]
    for k, sign in enumerate(signs):
        if sign is None:
            return "、".join(nodes) + "之間互相影響，方向依對象而定"
        direction *= sign
        word = "上升" if direction > 0 else "下降"
        if k < len(signs) - 1:
            parts.append(f"使{nodes[k + 1]}{word}")
        else:
            parts.append(f"最後回頭使{nodes[0]}" + ("再上升" if direction > 0 else "轉為下降"))
    return "，".join(parts)


def slowest(loop: dict) -> str:
    for key in ("years", "quarters", "same_quarter"):
        if key in loop["delays"]:
            return DELAY_TEXT[key]
    return "當季"


def evidence_text(loop: dict) -> str:
    count = Counter(e or "未標" for e in loop["evidence"])
    return "、".join(f"{k} 級 {v} 條" for k, v in sorted(count.items()))


def strengths(root: Path, loops: list[dict], universes: int, seed: int = 1) -> dict:
    """每個迴路在各宇宙「繞一圈後剩下多少」：各連結的強度乘上終點的反應幅度，再連乘。

    含調節邊的迴路不試算（調節的效果隨狀態改變，不能用一個數字代表）。
    """
    cat = Catalog(root)
    edge = cat.edge_by_id
    d = DEFAULTS
    out = defaultdict(list)
    for u in range(universes):
        uni = Universe(cat, 2, seed + u)
        for i, loop in enumerate(loops):
            if loop["via_moderator"]:
                continue
            value = 1.0
            for eid in loop["edges"]:
                p, e = uni.params.get(eid), edge[eid]
                target = cat.var[cat.root(e["to"]["var"])]
                reach = (d["stock_rate_by_tier"][target.get("tier") or "mid"] * d["decisions"]["stock_horizon_quarters"]
                         if target.get("kind") == "stock" else 0.5)
                value *= (p["gain"] if p else 0.0) * reach
            out[i].append(value)
    return {i: (float(np.median(v)), float(np.quantile(v, 0.1)), float(np.quantile(v, 0.9))) for i, v in out.items()}


def percent(x: float) -> str:
    return "不到 0.01%" if x < 0.0001 else f"{x:.2%}" if x < 0.01 else f"{x:.1%}"


def strength_text(stat) -> str:
    """繞一圈後剩下多少：中位數（較弱的宇宙到較強的宇宙）。"""
    if stat is None:
        return "含調節，未試算"
    median, low, high = stat
    return f"{percent(median)}（{percent(low)} 到 {percent(high)}）"


def build(root: Path, universes: int) -> str:
    report = check(root, max_len=6)
    loops = report["loops"]
    stats = strengths(root, loops, universes)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    named = load(root / "model/loops.json")
    sub_name = {s["id"]: s.get("name", s["id"]) for s in load(root / "model/subsystems.json")}
    var_sub = {v["id"]: v.get("subsystem") for v in load(root / "model/variables.json") + load(root / "model/candidate_variables.json")}
    edge_by_id = {e["id"]: e for e in load(root / "model/edges.json")}
    doc_status = {d["id"]: d for d in report["documented_loops"]}
    owner = {}
    for i, loop in enumerate(loops):
        for d in named:
            if set(loop["paths"]) <= set(d.get("relations") or []):
                owner[i] = d["id"]
                break
    lines: list[str] = []
    m = report["maturity"]
    lines += [f"資料版本 {manifest.get('version')}：{m['edges']} 條因果連結，6 條連結以內共 {len(loops)} 個迴路。"
              f"其中 {len(owner)} 個屬於已命名的 {len(named)} 個迴路，{len(loops) - len(owner)} 個是尚未命名的候選迴路。", ""]
    lines += ["## 已命名的迴路", "",
              "| 編號與名稱 | 怎麼運作 | 性質 | 在因果連結上 | 最慢的一段 | 依據 | 強弱試算 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for d in named:
        mine = [i for i, o in owner.items() if o == d["id"]]
        status = doc_status.get(d["id"], {}).get("match", "")
        best = min(mine, key=lambda i: (loops[i]["via_moderator"], len(loops[i]["edges"]))) if mine else None
        if best is None:
            cells = [status, "", "", ""]
        else:
            cells = [f"{status}（{len(mine)} 種走法）", slowest(loops[best]), evidence_text(loops[best]),
                     strength_text(stats.get(best))]
        lines.append("| " + " | ".join([f"{d['id']} {d.get('name') or ''}", (d.get("path") or "").replace("|", "/"),
                                        d.get("type") or "", *cells]) + " |")
    lines += ["", "## 尚未命名的候選迴路", "",
              "編號是這一版的暫時編號，資料更新後會變動；值得保留的請命名後移到上表。「甲國」「乙國」代表任意兩個國家。", ""]
    groups = defaultdict(list)
    for i, loop in enumerate(loops):
        if i in owner:
            continue
        subs = Counter(var_sub.get(edge_by_id[e]["from"]["var"]) for e in loop["edges"])
        groups[subs.most_common(1)[0][0]].append(i)
    n = 0
    for sub in sorted(groups, key=lambda k: -len(groups[k])):
        short = [i for i in groups[sub] if len(loops[i]["edges"]) <= 4]
        long = [i for i in groups[sub] if len(loops[i]["edges"]) > 4]
        lines += [f"### {sub_name.get(sub, sub)}（{len(groups[sub])} 個）", ""]
        if short:
            lines += ["| 暫時編號 | 迴路 | 性質 | 範圍 | 最慢的一段 | 依據 | 強弱試算 |", "| --- | --- | --- | --- | --- | --- | --- |"]
            same = Counter(sentence(loops[i]) for i in short)   # 同一句話可能走不同的連結，只列一次
            seen = set()
            for i in short:
                loop = loops[i]
                text = sentence(loop)
                if text in seen:
                    continue
                seen.add(text)
                n += 1
                if same[text] > 1:
                    text += f"（有 {same[text]} 條不同的路徑）"
                kind = loop["type"] + ("（經由調節）" if loop["via_moderator"] else "")
                lines.append(f"| c-{n:02d} | {text} | {kind} | {loop['scope']} | {slowest(loop)} | "
                             f"{evidence_text(loop)} | {strength_text(stats.get(i))} |")
            lines.append("")
        if long:
            kinds = Counter(loops[i]["type"] for i in long)
            lines += [f"另有 {len(long)} 個較長的迴路（5 到 6 條連結；" + "、".join(f"{k} {v} 個" for k, v in kinds.items())
                      + "），多半是上面幾個迴路再多繞一段，完整內容在檢查報告。", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="產生給人閱讀的因果迴路清單")
    parser.add_argument("root", type=Path)
    parser.add_argument("--universes", type=int, default=500)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    text = build(args.root, args.universes)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

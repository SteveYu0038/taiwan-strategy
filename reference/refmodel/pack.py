"""世界資料包的載入與檢查。

資料包是一個資料夾，內含九個 JSON 檔。這個模組只做兩件事：
1. 依 schema/world-pack.schema.json 檢查格式。
2. 檢查結構規則，例如不可有代數迴圈、每個數值要有來源。

檢查結果分兩級：error 會讓載入失敗，warning 只列出不擋。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema

FILES = ["manifest", "variables", "relations", "actors", "flows", "events", "assumptions", "scenarios", "sources"]
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema" / "world-pack.schema.json"


@dataclass
class Issue:
    level: str  # "error" 或 "warning"
    rule: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.rule} {self.where}: {self.message}"


class PackError(Exception):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("資料包檢查未通過：\n" + "\n".join(str(i) for i in issues if i.level == "error"))


@dataclass
class Pack:
    data: dict
    issues: list[Issue] = field(default_factory=list)

    def __getattr__(self, name: str):
        if name in FILES:
            return self.data[name]
        raise AttributeError(name)

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]


def load_pack(path: str | Path, strict: bool = True) -> Pack:
    """從資料夾讀入資料包並檢查。"""
    path = Path(path)
    data = {}
    for name in FILES:
        with open(path / f"{name}.json", encoding="utf-8") as fh:
            data[name] = json.load(fh)
    return pack_from_dict(data, strict=strict)


def pack_from_dict(data: dict, strict: bool = True) -> Pack:
    """由記憶體中的字典建立資料包並檢查。"""
    issues = validate(data)
    if strict and any(i.level == "error" for i in issues):
        raise PackError(issues)
    return Pack(data=data, issues=issues)


def save_pack(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        with open(path / f"{name}.json", "w", encoding="utf-8") as fh:
            json.dump(data[name], fh, ensure_ascii=False, indent=2)
            fh.write("\n")


def validate(data: dict) -> list[Issue]:
    issues: list[Issue] = []

    def err(rule, where, msg):
        issues.append(Issue("error", rule, where, msg))

    def warn(rule, where, msg):
        issues.append(Issue("warning", rule, where, msg))

    # 一、格式
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        schema = json.load(fh)
    validator = jsonschema.Draft202012Validator(schema)
    for e in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path)):
        err("格式", "/".join(str(p) for p in e.absolute_path), e.message)
    if issues:
        return issues  # 格式不對時，後面的檢查沒有意義

    variables = {v["id"]: v for v in data["variables"]}
    relations = data["relations"]
    actors = {a["id"]: a for a in data["actors"]}
    sources = {s["id"] for s in data["sources"]}
    events = {e["id"]: e for e in data["events"]}
    kinds = {f["kind"] for f in data["flows"]}

    # 二、代號不可重複
    for name, items in (("variables", data["variables"]), ("relations", relations), ("actors", data["actors"]),
                        ("events", data["events"]), ("assumptions", data["assumptions"]),
                        ("scenarios", data["scenarios"]), ("sources", data["sources"])):
        seen = set()
        for it in items:
            if it["id"] in seen:
                err("代號重複", name, it["id"])
            seen.add(it["id"])

    # 三、變數本身
    for v in variables.values():
        if not v["min"] < v["max"]:
            err("範圍", v["id"], "min 必須小於 max")
        elif not v["min"] <= v["init"] <= v["max"]:
            err("範圍", v["id"], "init 超出範圍")
        _check_source(v, sources, err, v["id"])
        if v["kind"] == "policy" and v["scope"] != "country":
            err("政策", v["id"], "政策槓桿必須屬於國家")

    # 四、因果關係
    for r in relations:
        rid = r["id"]
        src, dst = variables.get(r["from"]), variables.get(r["to"])
        if src is None or dst is None:
            err("參照", rid, "起點或終點不在變數字典中")
            continue
        if dst["kind"] == "policy":
            err("結構", rid, "政策槓桿只能由決策改變，不能作為關係的終點")
        link = r.get("link", "same")
        pair = (src["scope"], dst["scope"])
        if link == "same" and pair not in (("world", "world"), ("country", "country")):
            err("連結", rid, "link 為 same 時兩端的歸屬必須相同")
        if link == "broadcast" and pair != ("world", "country"):
            err("連結", rid, "link 為 broadcast 時必須由世界變數指向國家變數")
        if link == "aggregate" and pair != ("country", "world"):
            err("連結", rid, "link 為 aggregate 時必須由國家變數指向世界變數")
        if link in ("network", "cascade"):
            if pair != ("country", "country"):
                err("連結", rid, "經流動網路的關係兩端都必須是國家變數")
            if r.get("network") not in kinds:
                err("連結", rid, "network 必須是流動網路中已有的流動種類")
        if link == "cascade" and r["from"] != r["to"]:
            err("連結", rid, "cascade 的起點與終點必須是同一個變數")
        if r["delay"]["type"] == "first_order" and not (r["delay"].get("quarters") or 0) > 0:
            err("延遲", rid, "一階延遲必須給定大於零的季數")
        for key in ("condition", "moderator"):
            if key in r and r[key]["var"] not in variables:
                err("參照", rid, f"{key} 指向不存在的變數")
        _check_source(r, sources, err, rid)
        if r["dispute"] == "high" and not any(
            a["target"] == {"type": "relation", "id": rid} for a in data["assumptions"]
        ):
            warn("世界假設", rid, "爭議程度高的關係尚未列入世界假設")

    # 五、同一計算步內不可繞成圈：只看沒有延遲、終點是輔助變數的關係
    aux = {vid for vid, v in variables.items() if v["kind"] in ("aux", "flow")}
    graph: dict[str, list[str]] = {a: [] for a in aux}
    for r in relations:
        if r.get("link", "same") == "cascade" or r["delay"]["type"] != "none":
            continue
        if r["from"] in aux and r["to"] in aux:
            graph[r["from"]].append(r["to"])
    cycle = _find_cycle(graph)
    if cycle:
        err("代數迴圈", " → ".join(cycle), "回饋迴路必須經過至少一個存量或延遲")

    # 六、每個存量至少有一條流入或流出
    touched = {r["to"] for r in relations}
    for e in events.values():
        touched.update(x["var"] for x in e["effects"])
    for vid, v in variables.items():
        if v["kind"] == "stock" and vid not in touched and not v.get("decay") and not v.get("trend") \
                and not v.get("noise"):
            err("孤立存量", vid, "沒有任何流入、流出、趨勢或事件會改變這個存量")

    # 七、行動者
    if sum(1 for a in actors.values() if a["control"] == "player") > 1:
        err("行動者", "actors", "目前只支援一個玩家國家")
    for a in actors.values():
        for g in a["goals"]:
            if g not in variables or variables[g]["scope"] != "country":
                err("參照", a["id"], f"目標 {g} 必須是國家變數")
    for f in data["flows"]:
        if f["from"] not in actors or f["to"] not in actors:
            err("參照", f"flows/{f['kind']}", "流動的兩端必須是行動者")

    # 八、事件
    subsystems = set(data["manifest"].get("subsystems") or {v["subsystem"] for v in variables.values()})
    for e in events.values():
        for x in e.get("drivers", []) + e["effects"]:
            if x["var"] not in variables:
                err("參照", e["id"], f"變數 {x['var']} 不存在")
            elif e["scope"] == "world" and variables[x["var"]]["scope"] != "world":
                err("歸屬", e["id"], "世界事件只能讀寫世界變數")
        for c in e.get("coupling", []):
            if c["subsystem"] not in subsystems:
                err("參照", e["id"], f"子系統 {c['subsystem']} 不存在")
        _check_source(e, sources, err, e["id"])

    # 九、世界假設
    rel_ids = {r["id"] for r in relations}
    for a in data["assumptions"]:
        pool = rel_ids if a["target"]["type"] == "relation" else set(events)
        if a["target"]["id"] not in pool:
            err("參照", a["id"], "世界假設指向不存在的關係或事件")
        if not a["range"][0] <= a["range"][1]:
            err("範圍", a["id"], "合理範圍的下限不可大於上限")
        if not a["public"] and not a.get("signals"):
            warn("訊號", a["id"], "不公開的世界假設尚未指定可觀察的間接訊號")

    # 十、開局情境
    for s in data["scenarios"]:
        for key in s["init"]:
            vid, _, country = key.partition("@")
            if vid not in variables:
                err("參照", s["id"], f"變數 {vid} 不存在")
            if country and country not in actors:
                err("參照", s["id"], f"行動者 {country} 不存在")

    # 十一、每個政策領域至少三條路線
    domains: dict[str, int] = {}
    for v in variables.values():
        if v["kind"] == "policy":
            if "domain" not in v or "route" not in v or "step" not in v:
                err("政策", v["id"], "政策槓桿必須有 domain、route 與 step")
            else:
                domains[v["domain"]] = domains.get(v["domain"], 0) + 1
    for d, n in domains.items():
        if n < 3:
            err("多面性", d, f"這個政策領域只有 {n} 條路線，至少要三條")

    # 十二、體制與制度設定
    m = data["manifest"]
    if "regime" in m and (m["regime"]["var"] not in variables or variables[m["regime"]["var"]]["scope"] != "world"):
        err("參照", "manifest/regime", "體制狀態必須由一個世界變數決定")
    sv = m.get("institutions", {}).get("support_var")
    if sv and (sv not in variables or variables[sv]["scope"] != "country"):
        err("參照", "manifest/institutions", "support_var 必須是國家變數")
    return issues


def _check_source(item: dict, sources: set[str], err, where: str) -> None:
    refs = item.get("source") or []
    missing = [s for s in refs if s not in sources]
    if missing:
        err("來源", where, f"來源編號不存在：{missing}")
    if not refs and item["evidence"] != "D":
        err("來源", where, "沒有來源編號時，證據等級必須標為 D")


def _find_cycle(graph: dict[str, list[str]]) -> list[str] | None:
    """以深度優先搜尋找出一個迴圈；沒有則回傳 None。"""
    state: dict[str, int] = {}
    for start in graph:
        if state.get(start):
            continue
        stack = [(start, iter(graph[start]))]
        path = [start]
        state[start] = 1
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[node] = 2
                stack.pop()
                path.pop()
            elif state.get(nxt) == 1:
                return path[path.index(nxt):] + [nxt]
            elif not state.get(nxt):
                state[nxt] = 1
                stack.append((nxt, iter(graph[nxt])))
                path.append(nxt)
    return None

"""量測參考模型在目標規模下的運算時間。

用法：python3 tools/bench.py [--out docs/benchmark.md]
量到的是 Python 加 numpy 的參考實作；遊戲用的編譯語言核心預期更快，但要另行量測。
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT / "tools"))

from refmodel import Config, Engine, compile_pack, pack_from_dict  # noqa: E402
from synth import synth_pack  # noqa: E402

QUARTERS = 32


def timed(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def measure(per_subsystem: int, countries: int = 10, subsystems: int = 14) -> dict:
    t0 = time.perf_counter()
    pack = pack_from_dict(synth_pack(countries=countries, subsystems=subsystems, per_subsystem=per_subsystem))
    t_check = time.perf_counter() - t0
    t0 = time.perf_counter()
    model = compile_pack(pack)
    t_compile = time.perf_counter() - t0
    plain = Engine(model, Config(lookahead=0, attention=0))
    smart = Engine(model, Config(lookahead=2, consider=6, attention=2))

    def game(engine):
        st = engine.init_state([1])
        engine.run(st, QUARTERS)
        return st

    st = game(plain)
    assert np.isfinite(st.X).all()
    return dict(
        per_subsystem=per_subsystem, variables=model.n_var, edges=model.n_edge,
        calcs_per_game=model.n_edge * QUARTERS * 3,
        check=t_check, compile=t_compile,
        game_plain=timed(lambda: game(plain)),
        game_smart=timed(lambda: game(smart), repeat=2),
        forecast_plain=timed(lambda: plain.forecast(plain.init_state([1]), 100, 8, actors=False)),
        forecast_smart=timed(lambda: smart.forecast(smart.init_state([1]), 10, 8, actors=True), repeat=1),
        batch_200=timed(lambda: plain.run(plain.init_state(np.arange(200)), QUARTERS), repeat=1),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--sizes", default="10,20,30")
    args = ap.parse_args()
    rows = [measure(int(s)) for s in args.sizes.split(",")]
    cols = [
        ("每個子系統的變數", "per_subsystem", "{}"), ("變數實例", "variables", "{:,}"), ("實例邊", "edges", "{:,}"),
        ("一局的關係計算次數", "calcs_per_game", "{:,}"),
        ("檢查資料包（秒）", "check", "{:.2f}"), ("展開（秒）", "compile", "{:.2f}"),
        ("一局 32 季，無類玩家（秒）", "game_plain", "{:.2f}"),
        ("一局 32 季，九國類玩家前瞻（秒）", "game_smart", "{:.2f}"),
        ("前瞻預估 100 條 × 8 季，無類玩家（秒）", "forecast_plain", "{:.2f}"),
        ("前瞻預估 10 條 × 8 季，含類玩家（秒）", "forecast_smart", "{:.2f}"),
        ("批次 200 局 × 32 季，無類玩家（秒）", "batch_200", "{:.1f}"),
    ]
    lines = [
        "# 參考模型運算時間量測",
        "",
        f"- 量測環境：{platform.platform()}，Python {platform.python_version()}，numpy {np.__version__}，"
        f"{__import__('os').cpu_count()} 核心。這是雲端容器，不是 Mac mini。",
        "- 資料：`tools/synth.py` 隨機產生的合成資料包，10 個國家、14 個國家子系統加 4 個國際互動子系統。內容沒有意義，只用來量時間。",
        "- 實作：Python 加 numpy 的參考模型。遊戲用的編譯語言核心尚未撰寫，速度要另行量測。",
        "- 類玩家設定：九個系統國家每季各考慮 6 個槓桿、往前試算 2 季、最多採取 2 個行動。",
        "",
        "| 項目 | " + " | ".join(f"規模 {k + 1}" for k in range(len(rows))) + " |",
        "| --- |" + " ---: |" * len(rows),
    ]
    for label, key, fmt in cols:
        lines.append(f"| {label} | " + " | ".join(fmt.format(r[key]) for r in rows) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

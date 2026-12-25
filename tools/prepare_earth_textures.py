"""下載並整理畫面原型用的地球貼圖。

來源都是 NASA 公開發布的影像（Blue Marble Next Generation、Black Marble 2016、GEBCO 高程、Blue Marble 雲圖）。
輸出放在 prototypes/assets/earth/，兩個畫面原型共用同一組檔案，比較才公平。

用法：python3 tools/prepare_earth_textures.py [--cache /tmp/tex]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None
BASE = "https://assets.science.nasa.gov/content/dam/science/esd/eo"
SOURCES = {
    "day.jpg": f"{BASE}/images/bmng/bmng-topography-bathymetry/december/world.topo.bathy.200412.3x5400x2700.jpg",
    "night.jpg": f"{BASE}/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg",
    "elev.jpg": f"{BASE}/images/bmng/topography/gebco_08_rev_elev_5400x2700.jpg",
    "clouds.jpg": f"{BASE}/content-feature/bluemarble/images/cloud_combined_2048.jpg",
}
OUT = Path(__file__).resolve().parents[1] / "prototypes" / "assets" / "earth"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/tex")
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (cache / name).exists():
            print("下載", url)
            urllib.request.urlretrieve(url, cache / name)
    OUT.mkdir(parents=True, exist_ok=True)

    # 白天底圖：4096 × 2048
    Image.open(cache / "day.jpg").convert("RGB").resize((4096, 2048), Image.LANCZOS).save(
        OUT / "earth_day_4k.jpg", quality=88)

    # 夜間燈光：只留亮度，分 8K 與 4K 兩級，用來測試分級載入
    night = Image.open(cache / "night.jpg").convert("L")
    for size, tag in (((8192, 4096), "8k"), ((4096, 2048), "4k")):
        night.resize(size, Image.LANCZOS).save(OUT / f"earth_night_{tag}.jpg", quality=85)

    # 雲圖
    Image.open(cache / "clouds.jpg").convert("L").save(OUT / "earth_clouds_2k.jpg", quality=88)

    # 高程轉法線貼圖。切線方向朝東、副切線朝北；經度方向依緯度修正距離
    elev = Image.open(cache / "elev.jpg").convert("L").resize((4096, 2048), Image.LANCZOS)
    h = np.asarray(elev.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32) / 255.0
    lat = (0.5 - (np.arange(2048) + 0.5) / 2048) * np.pi
    coslat = np.maximum(np.cos(lat), 0.05)[:, None]
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / coslat  # 往東
    dy = np.zeros_like(h)
    dy[1:-1] = h[:-2] - h[2:]  # 往北（影像的列是由北到南）
    strength = 60.0
    n = np.stack([-dx * strength, -dy * strength, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(np.round((n * 0.5 + 0.5) * 255).astype(np.uint8)).save(OUT / "earth_normal_4k.jpg", quality=90)

    # 陸地遮罩（白是陸地）與高度，各 2048 × 1024
    land = elev.point(lambda v: 255 if v > 2 else 0).filter(ImageFilter.GaussianBlur(1.2))
    land.resize((2048, 1024), Image.LANCZOS).save(OUT / "earth_land_2k.jpg", quality=88)
    for f in sorted(OUT.iterdir()):
        print(f.name, f.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()

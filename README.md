# 蕃薯的博弈｜技術驗證用原型

這個分支只放**驗證用、可丟棄**的程式，用來回答「世界模型算不算得動」與「畫面用哪種技術」兩個問題。
它不是遊戲本體；正式開發尚未開始，格式、數值與做法都是提案，未經核定。

| 內容 | 位置 | 用途 |
| --- | --- | --- |
| 世界資料包格式 | `schema/world-pack.schema.json` | 世界模型交給引擎的九個檔案長什麼樣子（提案 S0.1） |
| 參考模型 | `reference/refmodel/` | 用 Python 寫的每季結算，拿來檢驗世界模型、產生可重播的標準對局 |
| 示意資料包 | `world/demo/` | 虛構的甲乙丙三國，只為了讓每一種機制都被測試到 |
| 測試 | `tests/` | 39 項，涵蓋重播、反應形狀、事件、類玩家決策、制度 |
| 量測工具 | `tools/synth.py`、`tools/bench.py` | 產生目標規模的合成資料包並量運算時間 |
| 畫面原型（網頁技術） | `prototypes/earth-web/` | three.js 的夜航地球 |
| 畫面原型（Godot） | `prototypes/earth-godot/` | Godot 4.8 的夜航地球，同一個場景 |
| 兩版共用素材 | `prototypes/assets/` | 地球貼圖與示意場景資料 |

> 示意資料包與畫面裡的國家、城市、航線、數值都是測試用的示意資料，不是遊戲設定。

## 一、參考模型

需要 Python 3.11 以上、numpy 與 jsonschema；測試另需 pytest。

```bash
python3 -m pytest tests -q              # 39 項測試
python3 tools/bench.py --out docs/benchmark.md   # 三種規模的運算時間，約 5 分鐘
```

跑一局示意對局：

```python
import sys; sys.path.insert(0, "reference")
from refmodel import load_pack, compile_pack, Engine

pack = load_pack("world/demo")            # 載入時會做結構檢查，有錯誤就停
engine = Engine(compile_pack(pack))
result = engine.run(engine.init_state([7]), 32)   # 種子 7，32 季
print(result.digest())                    # 同種子、同資料包、同決策，指紋一定相同
```

已實作的機制：

- 每季結算 12 步，前五步（慢變數、市場結算、行動者決策、事件、跨國流動）對齊世界系統模型的推進順序。
- 六種反應形狀：線性、報酬遞減、門檻、報酬遞增、籌碼折舊、遲滯。
- 條件式關係、交互作用、體制切換（進入與退出門檻不同）、沿流動網路的連鎖。
- 事件：機率隨狀態變動、規模厚尾、跨子系統連動、預警。
- 世界假設：每局抽選，可設為不公開，行動者只能從訊號慢慢修正判斷。
- 類玩家國家：每個系統國家用同一套規則，每季往前試算幾季再選行動，並依結果調整偏好。
- 制度：行政命令、預算、修法三條路線，各有通過、修正後通過、卡關三種結果。
- 決定性重播、共同亂數的反事實比較、前瞻預估、影響來源歸因。

### 量測結果摘要

完整表格在 `docs/benchmark.md`。量測環境是雲端容器（4 核心），不是 Mac mini；資料是 10 國、14 個國家子系統加 4 個國際互動子系統的合成資料包。

| 項目（每子系統 20 個變數，共 2,880 個變數實例） | 時間 |
| --- | ---: |
| 一局 32 季，各國不做前瞻 | 0.21 秒 |
| 一局 32 季，九個系統國家各自前瞻試算 | 16.3 秒 |
| 前瞻預估 100 條路徑 × 8 季，各國不做前瞻 | 1.27 秒 |
| 前瞻預估 10 條路徑 × 8 季，各國都做前瞻 | 50.3 秒 |

可以確定的事：模型本身的計算量很小；運算量幾乎都花在「類玩家國家的前瞻試算」，它讓一局的時間放大數十倍。
還不能確定的事：這是 Python 參考實作的數字，遊戲用的編譯語言核心尚未撰寫，實際速度需另行量測。

### 已知缺口

- 變數的適用範圍只有「世界」與「每個國家」，尚未支援「每對國家」（雙邊緊張、同盟承諾、對他國意圖的判斷）。
- 非線性類型尚未提供「未歸類」的登記方式。
- 示意資料包只有 6 個子系統；十四個子系統的變數字典要等世界系統模型提供。
- 來源編號、歷史型態驗證（五道驗證關卡的後三道）尚未實作。

## 二、畫面原型

兩個原型畫的是同一個場景：同一組貼圖、同一份場景資料（`prototypes/assets/scene.json`）、同樣的鏡頭路徑與著色算法，差別只在技術。
內容包含地球晝夜、城市燈光、雲層與雲影、大氣光暈、流動的航線、城市標籤、俯衝到台灣的穿雲轉場，以及低、中、高三級畫質。
區域沙盤與台灣沙盤不在這次範圍內。

![兩版並排](docs/screenshots/compare-earth.jpg)
![俯衝到台灣](docs/screenshots/compare-taiwan.jpg)

上圖是在沒有顯示卡的雲端機器上用軟體繪圖產生的，只能確認兩版畫面一致，**不能代表實際幀率**。

### 網頁技術版

```bash
cd prototypes/earth-web
npm install
npm run dev          # 開啟終端機顯示的網址
```

網址可加參數：`?quality=low|mid|high` 指定畫質，`?bench=1` 開啟後自動量測。

### Godot 版

安裝 Godot 4.8 穩定版（標準版即可，不需要 .NET 版），然後：

```bash
godot --path prototypes/earth-godot
# 量測：關掉垂直同步，跑完自動結束，結果印在終端機
godot --path prototypes/earth-godot -- --quality=high --bench --uncapped --quit
# 自動截圖
godot --path prototypes/earth-godot -- --quality=mid --shot=/tmp/earth.png
```

匯出 Windows 版（需先在 Godot 安裝匯出範本）：`godot --headless --path prototypes/earth-godot --export-release "Windows Desktop" 輸出路徑/earth-godot.exe`，再把 `prototypes/assets` 複製到執行檔旁邊。

注意：Godot 版要用預設的 Forward+ 繪圖模式。改用相容模式（`--rendering-driver opengl3`）時，Godot 對顏色的處理方式不同，畫面會偏暗。

### 量測方式

兩版按「執行量測」後跑同一段流程：暖機 3 秒、環繞 10 秒、俯衝到台灣、停留 2 秒、拉回。
輸出平均格率、最慢 1% 的格率、最長單格時間，以及高畫質 8K 貼圖的載入時間。
另外輸出顯示晶片每格實際花費的毫秒數（`gpuMs`）；這個數字不受垂直同步或格率上限影響，用來判斷真正的餘裕。網頁版要瀏覽器提供計時功能才有這一項。
不管視窗多大，算圖高度固定為低 1080、中 1440、高 2160。
瀏覽器的格率上限等於螢幕更新率，所以網頁版看的是「有沒有掉格」；Godot 版可以加 `--uncapped` 看沒有上限時的格率。

### 技術驗證五個問題的現況

| 問題 | 現況 |
| --- | --- |
| 畫質能否接近樣張 | 兩版都已可看，待與 4K 樣張並排評定 |
| 本機跑得順不順 | **尚未量測**，要在 Mac mini 上執行 |
| 鏡頭切換是否順暢 | 穿雲轉場兩版都已做，順暢度要在本機看 |
| 開發與檢查是否順手 | 兩版都能自動截圖；程式量相近（Godot 版約 590 行，網頁版約 430 行，都含著色程式） |
| Windows 版能否產出 | Godot 版已在 Linux 上匯出 Windows 執行檔（約 105 MB，貼圖另放在執行檔旁的 `assets/`），**尚未在 Windows 上執行過**；網頁版尚未包成桌面程式 |

### 素材來源

地球貼圖由 `tools/prepare_earth_textures.py` 從 NASA 公開影像下載並處理：Blue Marble Next Generation（2004 年 12 月，含地形與海底地形）、Black Marble 2016、GEBCO 高程圖、Blue Marble 雲圖。
依一般理解，NASA 影像可自由使用並應標示來源；正式發行前需再確認各影像的使用條款（需驗證）。
中文字型使用作業系統內建字型，未附字型檔。

# ArchFieldTagger

[![DOI](https://zenodo.org/badge/github/1480991815.svg)](https://doi.org/10.5281/zenodo.24756821)
[![License: AGPL v3](https://img.shields.io/badge/Code%20License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Model License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Model%20Weights-CC%20BY--NC--SA%204.0-lightgrey.svg)](./MODEL_LICENSE.md)

**ArchFieldTagger** 是一套專為考古田野發掘設計的「**田野照片字牌自動辨識、EXIF 連拍分組與人工校對建檔工作站**」。系統透過輕量視覺辨識（旋轉框YOLO-OBB）與外部化正規表示式，協助田野團隊在每日收工後於數分鐘內完成照片清冊與結構化關鍵字建檔，同時確保原始田野照片全程唯讀不動。

**ArchFieldTagger** is an AI-assisted workflow for indexing archaeological excavation photographs. Using oriented object detection (YOLO-OBB) and OCR, it automatically reads excavation photo boards, groups photos by EXIF timestamps, and provides a web interface for manual validation and structured catalog export while keeping original images read-only.
---

## ✨ 核心功能 (Key Features)

- **藍背板四角透視拉正與紅通道淨化**：自動偵測田野大字牌與現象小牌，消除斜拍梯形變形與溝槽陰影，並支援 0°/180° 雙向 OCR 自動翻正。
- **規則與程式碼完全解耦 (`config.yaml`)**：遺址代碼白名單與各行正規表示式（方格系統／探坑系統／層位／界牆方位／現象編號）皆由外部 YAML 控制，可依不同考古團隊規範自由客製。
- **單一總索引庫與原圖唯讀保護**：支援跨磁碟區讀取照片，不更動原案件資料夾結構；自動按「案件代碼 / 日期批次」歸檔 JSON 並即時彙整全案件 `project_summary.csv`。
- **三道批次防呆機制**：副檔名白名單過濾、預設非遞迴掃描與單次張數上限保護，防止誤選上層年份總目錄。
- **高效人工校對介面 (Gradio Web UI)**：提供原圖與放大字牌雙視窗對照、EXIF 時間軸總覽表點擊跳轉，以及「同連拍組批次套用」、「區間批次套用」與「本日遺址日期統一」等省工工具。

---

## 🚀 快速開始 (Quick Start)

### 1. 環境建置 (Environment Setup)
建議使用 Python 3.10（Conda 或 venv）：

```bash
git clone https://github.com/AlbertLiu1025/ArchFieldTagger.git
cd ArchFieldTagger

# (選配) 若有 NVIDIA GPU，建議先安裝對應 CUDA 版本的 PyTorch
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

### 2. 下載模型權重與設定檔 (Weights & Configuration)
1. 前往本專案的 **Releases** 頁面下載預訓練權重 `current_best.pt`，放置於 `models/current_best.pt`。
2. 複製範例設定檔並依單位需求編輯：

```bash
cp config.example.yaml config.yaml
```

3. 編輯 `config.yaml`，確認 `obb_weights`、`index_root` 與 `known_sites`（遺址代碼白名單）。

### 3. 啟動工作站 (Launch)

```bash
python app.py
```

啟動後瀏覽器將自動開啟 `http://127.0.0.1:7862`。若需供同區域網路工作站連線使用，請將 `app.py` 末行之 `server_name` 改為 `"0.0.0.0"`。

---
[團隊成員安裝與使用手冊](./USER_GUIDE.md)
---

## 📜 授權與著作權聲明 (Licensing & Dual Licensing)

- **原始碼 (Source Code)**：依據 **GNU Affero General Public License v3.0 (AGPL-3.0)** 授權開源（詳見 [`LICENSE`](./LICENSE)）。
- **預訓練模型權重 (Model Weights)**：依據 **CC BY-NC-SA 4.0** 僅供學術研究、教育訓練及公部門／非營利文化資產保存作業使用（詳見 [`MODEL_LICENSE.md`](./MODEL_LICENSE.md)）。
- **第三方相依套件**：本工具呼叫 `ultralytics`（AGPL-3.0）與 `EasyOCR`（Apache-2.0），使用者於安裝時須遵守各該套件之原始授權條款。
- **商業授權洽詢**：若私人營利機構有商業導入需求，請聯繫作者洽詢獨立授權。

---

## 📖 引用方式 (Citation)

若本工具對您的學術研究或田野計畫有所幫助，請依以下格式引用：

**APA / 一般文字引用：**
> Liu, Ting-Yu. (2026). *ArchFieldTagger: an AI-assisted Workflow for Indexing Archaeological Field Photographs* (Version v0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24756821

**BibTeX：**
```bibtex
@software{archfieldtagger_2026,
  author       = {Liu, Ting-Yu},
  title        = {ArchFieldTagger: an AI-assisted Workflow for Indexing Archaeological Field Photographs},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.1.0},
  doi          = {10.5281/zenodo.24756821},
  url          = {https://github.com/AlbertLiu1025/ArchFieldTagger}
}
```

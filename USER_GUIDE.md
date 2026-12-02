# ArchFieldTagger 團隊成員安裝與每日使用手冊

本工具用於每日收工後，自動辨識田野照片字牌、依 EXIF 拍攝時間分組並產出結構化關鍵字索引庫。**全程對原始照片唯讀，不會修改或搬動任何原始影像檔。**

---

## 一、 首次安裝步驟（每台電腦只需做一次，約 10 分鐘）

### 步驟 1：安裝 Miniconda 與 Git（若電腦已有可略過）
1. 下載並安裝 **Miniconda (Python 3.10+)**（安裝過程一路按 Next 即可）。
2. 下載並安裝 **Git for Windows**（安裝過程一路按 Next 即可）。

### 步驟 2：建立獨立 Python 環境並下載程式
打開開始功能表的 **Anaconda Prompt**，依序複製貼上以下指令並按 `Enter`：

```bash
# 1. 建立並啟動專屬環境
conda create -n arch_tagger python=3.10 -y
conda activate arch_tagger

# 2. 切換到你想放程式的磁碟機（例如 D 槽）並下載專案
D:
git clone [https://github.com/AlbertLiu1025/ArchFieldTagger.git](https://github.com/AlbertLiu1025/ArchFieldTagger.git)
cd ArchFieldTagger

# 3. 安裝必要套件（首次安裝 EasyOCR 與 PyTorch 約需 3~5 分鐘）
pip install -r requirements.txt
```

### 步驟 3：下載模型權重與建立設定檔
1. 前往專案網頁的 **Releases** 頁面：  
   `https://github.com/AlbertLiu1025/ArchFieldTagger/releases`
2. 下載最新版本的 **`current_best.pt`**，在 `ArchFieldTagger` 資料夾內建立一個 **`models`** 資料夾，把 `current_best.pt` 放進去（路徑為 `D:\ArchFieldTagger\models\current_best.pt`）。
3. 複製範例設定檔為正式設定檔：
   ```bash
   copy config.example.yaml config.yaml
   ```
4. 用記事本或 VS Code 打開 **`config.yaml`**，修改以下三項即可：
   * `index_root`：改成你想存放索引庫的路徑（例如 `"D:/ArchFieldTagger_Index"`，或單位共同指定的路徑）。
   * `known_sites`：確認常用的遺址代碼有列在清單內。
   * *(選用)* 若某案件字牌格式特殊、不適用內建規則，將 `strict_unit_regex` 改為 `false` 即可切換為通用純 OCR 模式。

---

## 二、 每日田野收工操作流程（約 3～5 分鐘）

### 1. 啟動系統
打開 **Anaconda Prompt**，輸入：
```bash
conda activate arch_tagger
D:
cd D:\ArchFieldTagger
python app.py
```
稍候幾秒（首次啟動會自動下載 OCR 英文語言包），瀏覽器會自動開啟 **`http://127.0.0.1:7862`**。

### 2. 第一分頁（Tab 1）：掃描當日照片資料夾
1. 在「**目標照片資料夾路徑**」貼上當日拍照資料夾（例如 `Z:\2026_發掘照片\2105-CK-07\20261203`）。
   > ⚠️ **防呆提醒**：系統預設不掃描子資料夾且單次上限 300 張，請直接指定到「單日照片資料夾」，勿選上層年份總目錄。
2. 點擊 **「🚀 開始掃描與辨識」**，等待進度條跑完（系統會自動寫入總索引庫，完全不會動到原始資料夾）。

### 3. 第二分頁（Tab 2）：時間軸快檢與批次套用
1. 切換到第二分頁，選擇剛掃描的 **案件代碼** 與 **日期批次**。
2. 系統已依 **EXIF 拍攝時間** 排好順序並自動分出連拍組（`burst_group_id`）：
   * **核對字牌**：點選清單列，右側會同時顯示**原圖縮圖**與**放大拉正後的字牌截圖**，方便核對文字。
   * **整日遺址統一**：若整批為同一案件，可直接一鍵套用遺址代碼。
   * **連拍／區間批次套用**：同一探坑連續拍了多張（含無字牌特寫或字牌反光誤判），只要改好其中一張的坑號與層位，設定區間頭尾或按「套用至同連拍組」，即可一次修正整組照片。
3. 全部確認後，系統會自動更新該案件總表 **`project_summary.csv`** 供後續建檔與查詢使用。

---

## 三、 日後程式更新方式

當專案有發布新功能時，只需在 **Anaconda Prompt** 執行兩行指令即可更新（不會影響你自己的 `config.yaml` 與 `models/` 權重）：

```bash
D:
cd D:\ArchFieldTagger
git pull
```
*(若新版本有更新模型權重，再到 GitHub Releases 頁面重新下載覆蓋 `models/current_best.pt` 即可。)*

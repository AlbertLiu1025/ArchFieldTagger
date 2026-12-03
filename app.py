import csv
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import easyocr
import gradio as gr
import yaml
from PIL import Image, ImageOps

from step1_obb_tag_extractor import ArchOBBTagExtractor, imwrite_unicode
from step2_batch_ocr_to_json import (
    ConfigurableTagParser,
    assign_burst_groups,
    read_exif_datetime,
    run_dual_orientation_ocr,
)
import piexif  # 新增 piexif 模組，用於處理 EXIF 資訊

# ==============================================================================
# 0. 補充寫入 XPKeywords (0x9C9E) 的功能，供人工校對後將關鍵字寫回 JPEG EXIF
# ==============================================================================

INVALID_TAG_TOKENS = {"N/A", "NA", "無", "none", "null", "nil", "unknown", "unk", "未標註", "-", ""}

def build_xp_keywords(site: str, pit: str, level: str, feat: str | list | None) -> str:
    """
    將 [遺址代號, 探坑編號, 層位/界牆, 現象編號(支援多個拆分)] 清理去重後，
    以英文分號 ';' 串接，供 Windows 檔案總管識別為獨立「標記」。
    範例: '2105-CK-07;E3-T3P3;L31;FP01;FP02'
    """
    tokens: list[str] = []

    # 1. 依序放入：遺址代號、探坑編號、層位/界牆
    for val in (site, pit, level):
        s = str(val or "").strip()
        if s and s.upper() not in INVALID_TAG_TOKENS:
            tokens.append(s)

    # 2. 拆分多個現象編號（支援逗號、頓號、分號、斜線、空白分隔）
    if isinstance(feat, (list, tuple)):
        raw_feats = [str(x).strip() for x in feat]
    else:
        raw_feats = re.split(r"[;；,，、/|｜\s]+", str(feat or "").strip())

    for f in raw_feats:
        f_clean = f.strip()
        if f_clean and f_clean.upper() not in INVALID_TAG_TOKENS:
            tokens.append(f_clean)

    # 3. 保留順序去除重複項目，以英文分號串接
    return ";".join(dict.fromkeys(tokens))


def write_xp_keywords_to_jpeg(img_path: str, keywords_str: str) -> None:
    """
    將分號分隔字串轉為 UTF-16LE 無損寫入 JPEG 的 XPKeywords (0x9C9E)，
    保留原始拍攝時間與所有 EXIF 資訊，不重新壓縮畫質。
    """
    try:
        exif_dict = piexif.load(img_path)
    except Exception:
        exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

    # 相容 Sony 相機 (DSC*)：SceneType 若為 int 需轉為 bytes，否則 piexif.dump 會報錯
    exif_ifd = exif_dict.get("Exif", {})
    if isinstance(exif_ifd.get(piexif.ExifIFD.SceneType), int):
        exif_ifd[piexif.ExifIFD.SceneType] = bytes([exif_ifd[piexif.ExifIFD.SceneType]])

    # Windows XPKeywords 規定格式：UTF-16LE 編碼 + 2 bytes 結尾空字元
    encoded = keywords_str.encode("utf-16le") + b"\x00\x00"
    exif_dict.setdefault("0th", {})[piexif.ImageIFD.XPKeywords] = tuple(encoded)

    exif_bytes = piexif.dump(exif_dict)
    piexif.insert(exif_bytes, img_path)
# ==============================================================================
# 1. 設定載入與模型常駐快取（免重複冷啟動）
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CONFIG_PATH = BASE_DIR / "config.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

_MODEL_CACHE = {"extractor": None, "ocr_reader": None}


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"找不到設定檔：{CONFIG_PATH}")
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def get_models(cfg: dict):
    if _MODEL_CACHE["extractor"] is None:
        weights = Path(cfg["obb_weights"])
        _MODEL_CACHE["extractor"] = ArchOBBTagExtractor(weights, imgsz=1024, conf=0.25)
    if _MODEL_CACHE["ocr_reader"] is None:
        use_gpu = _MODEL_CACHE["extractor"].device != "cpu"
        _MODEL_CACHE["ocr_reader"] = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
    return _MODEL_CACHE["extractor"], _MODEL_CACHE["ocr_reader"]


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    return cleaned or "UNNAMED"


# ==============================================================================
# 2. 總索引庫讀寫與自動彙整 project_summary.csv
# ==============================================================================
def get_index_root(cfg: dict) -> Path:
    root = Path(cfg.get("index_root", BASE_DIR / "_Photo_Index"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def list_projects(index_root: Path) -> list[str]:
    if not index_root.exists():
        return []
    return sorted([p.name for p in index_root.iterdir() if p.is_dir() and (p / "daily").exists()])


def list_batches(index_root: Path, project_key: str) -> list[str]:
    if not project_key:
        return []
    daily_dir = index_root / project_key / "daily"
    if not daily_dir.exists():
        return []
    return sorted([p.stem for p in daily_dir.glob("*.json")], reverse=True)


def save_manifest_atomic(json_path: Path, data: dict) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(json_path)


def rebuild_project_summary_csv(project_dir: Path) -> Path:
    """自動合併該案件 daily/*.json 產出全案件總表 project_summary.csv。"""
    daily_dir = project_dir / "daily"
    out_csv = project_dir / "project_summary.csv"
    fields = [
        "batch_id", "record_id", "filename", "exif_time", "burst_group", "review_status",
        "site", "pit", "level", "wall_face", "feature", "date", "keywords", "note", "orig_img_path",
    ]
    all_rows = []
    for jf in sorted(daily_dir.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        batch_id = jf.stem
        for r in d.get("records", []):
            m = r.get("manual", {})
            all_rows.append({
                "batch_id": batch_id,
                "record_id": r.get("record_id", ""),
                "filename": r.get("filename", ""),
                "exif_time": r.get("exif_time", ""),
                "burst_group": r.get("burst_group", ""),
                "review_status": r.get("review_status", ""),
                "site": m.get("site", ""),
                "pit": m.get("pit", ""),
                "level": m.get("level", ""),
                "wall_face": m.get("wall_face", ""),
                "feature": m.get("feature", ""),
                "date": m.get("date", ""),
                "keywords": "; ".join(m.get("keywords", [])),
                "note": m.get("note", ""),
                "orig_img_path": r.get("orig_img_path", ""),
            })

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    return out_csv


def load_pil_resized(img_path: str, max_side: int = 1280) -> Image.Image | None:
    if not img_path:
        return None
    p = Path(img_path)
    if not p.exists():
        return None
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return im.copy()
    except Exception:
        return None


def build_table_rows(records: list[dict], status_filter: str) -> tuple[list[list], list[int]]:
    rows, idx_map = [], []
    for i, r in enumerate(records):
        st = r.get("review_status", "PENDING")
        if status_filter != "全部" and st != status_filter:
            continue
        m = r.get("manual", {})
        rows.append([
            i + 1,
            r.get("burst_group", ""),
            st,
            r.get("filename", ""),
            m.get("site", ""),
            m.get("pit", ""),
            m.get("level", ""),
            m.get("feature", ""),
            m.get("date", ""),
            ", ".join(m.get("keywords", [])),
        ])
        idx_map.append(i)
    return rows, idx_map


def build_stats_markdown(records: list[dict], project_key: str = "", batch_id: str = "") -> str:
    if not records:
        return "### 📊 尚未載入批次資料"
    total = len(records)
    reviewed = sum(1 for r in records if r.get("review_status") == "REVIEWED")
    pending = sum(1 for r in records if r.get("review_status") == "PENDING")
    no_tag = sum(1 for r in records if r.get("review_status") == "NO_TAG")
    title = f"【{project_key} / {batch_id}】" if project_key else ""
    return (
        f"### 📊 {title}審查進度：已完成 **{reviewed} / {total}** 張 "
        f"｜ 🟡 待審查: **{pending}** ｜ ⚪ 無字牌: **{no_tag}**"
    )


# ==============================================================================
# 3. Gradio 雙分頁主介面
# ==============================================================================
def create_app() -> gr.Blocks:
    cfg_init = load_config()
    idx_root_init = get_index_root(cfg_init)
    known_sites_init = cfg_init.get("known_sites") or []
    proj_choices_init = list_projects(idx_root_init)
    first_proj = proj_choices_init[0] if proj_choices_init else None
    batch_choices_init = list_batches(idx_root_init, first_proj) if first_proj else []
    first_batch = batch_choices_init[0] if batch_choices_init else None

    with gr.Blocks(title="ArchFieldTagger — 路線 A 田野照片關鍵字工作站") as demo:
        state_data = gr.State({})
        state_json_path = gr.State("")
        state_idx = gr.State(0)
        state_idx_map = gr.State([])
        state_proj = gr.State(first_proj or "")
        state_batch = gr.State(first_batch or "")

        gr.Markdown(
            f"## 🏷️ ArchFieldTagger (路線 A) — 考古田野照片關鍵字自動建檔與校對工作站\n"
            f"📂 目前總索引庫位置：`{idx_root_init}`"
        )

        with gr.Tabs() as tabs:
            # ------------------------------------------------------------------
            # Tab 1: 掃描與辨識新資料夾
            # ------------------------------------------------------------------
            with gr.Tab("🚀 1. 掃描與辨識新資料夾", id="tab_scan"):
                gr.Markdown("將當日照片資料夾路徑貼在下方（支援 `Z:\\`、外包磁碟區或本機路徑，原圖全程唯讀不動）。")
                with gr.Row():
                    in_folder_path = gr.Textbox(
                        label="目標照片資料夾路徑",
                        placeholder=r"例如：D:\FieldPhotos\SiteA\20260304",
                        scale=4,
                    )
                    in_project_select = gr.Dropdown(
                        label="歸檔案件代碼（選填；留空則由 OCR 自動判斷）",
                        choices=["(自動由 OCR 判斷)"] + known_sites_init,
                        value="(自動由 OCR 判斷)",
                        allow_custom_value=True,
                        scale=2,
                    )
                with gr.Row():
                    in_batch_name = gr.Textbox(
                        label="批次名稱（留空預設取資料夾名稱，例如 20260304）",
                        placeholder="留空自動帶入資料夾名稱",
                        scale=2,
                    )
                    chk_recursive = gr.Checkbox(
                        label="包含子資料夾（預設關閉，防止誤選年份總目錄）",
                        value=False,
                        scale=2,
                    )
                    btn_run_ocr = gr.Button("⚡ 開始辨識並存入總索引庫", variant="primary", scale=2)

                txt_scan_log = gr.Textbox(label="辨識執行日誌", lines=12, interactive=False)

            # ------------------------------------------------------------------
            # Tab 2: 總庫瀏覽與人工校對
            # ------------------------------------------------------------------
            with gr.Tab("🏷️ 2. 總庫校對與清冊匯出", id="tab_review"):
                with gr.Row():
                    ddl_project = gr.Dropdown(
                        label="1. 選擇案件 (Project)",
                        choices=proj_choices_init,
                        value=first_proj,
                        scale=2,
                    )
                    ddl_batch = gr.Dropdown(
                        label="2. 選擇日期批次 (Batch)",
                        choices=batch_choices_init,
                        value=first_batch,
                        scale=2,
                    )
                    ddl_filter = gr.Dropdown(
                        label="狀態篩選",
                        choices=["全部", "PENDING", "NO_TAG", "REVIEWED"],
                        value="全部",
                        scale=1,
                    )
                    btn_refresh_repo = gr.Button("🔄 重新整理總庫", scale=1)
                    btn_load_batch = gr.Button("📂 載入批次", variant="primary", scale=1)

                md_stats = gr.Markdown("### 📊 請於上方選擇案件與批次載入")
                txt_msg = gr.Textbox(label="系統狀態訊息", interactive=False)

                with gr.Row():
                    with gr.Column(scale=6):
                        img_orig = gr.Image(label="田野原始照片預覽", type="pil", height=520)
                        md_meta = gr.Markdown("尚未載入照片。")
                        with gr.Row():
                            btn_prev = gr.Button("⬅️ 上一張")
                            num_jump = gr.Number(label="跳至編號 (#)", value=1, precision=0)
                            btn_jump = gr.Button("跳轉")
                            btn_next = gr.Button("下一張 ➡️")

                    with gr.Column(scale=5):
                        img_tag = gr.Image(label="字牌拉正放大截圖 (核對用)", type="pil", height=210)
                        with gr.Row():
                            in_site = gr.Textbox(label="1. 遺址代號 (site)")
                            in_pit = gr.Textbox(label="2. 探坑編號 (pit)")
                        with gr.Row():
                            in_level = gr.Textbox(label="3. 層位/界牆 (level)")
                            in_date = gr.Textbox(label="4. 拍攝日期 (date)")
                        with gr.Row():
                            in_wall = gr.Textbox(label="牆面方位 (wall_face)")
                            in_feat = gr.Textbox(label="現象編號 (feature)")
                        in_keywords = gr.Textbox(
                            label="額外關鍵字 (以逗號分隔，例如：特寫, 陶片, 墓葬)",
                            placeholder="特寫, 現象清整",
                        )
                        in_note = gr.Textbox(label="備註 (note)", lines=2)

                        with gr.Row():
                            btn_save_next = gr.Button("💾 儲存並下一張 (標記 REVIEWED)", variant="primary")
                            btn_apply_burst = gr.Button("📋 套用到同連拍組")

                        with gr.Accordion("⚡ 進階批次套用工具", open=False):
                            with gr.Row():
                                num_range_a = gr.Number(label="起始編號 (#)", value=1, precision=0)
                                num_range_b = gr.Number(label="結束編號 (#)", value=1, precision=0)
                                btn_apply_range = gr.Button("↔️ 套用目前欄位至區間")
                            btn_apply_day_site = gr.Button("📅 將目前「遺址＋日期」套用到本日全部照片")
                            btn_write_xp_keywords = gr.Button(
                                "💾 將關鍵字寫入 JPEG EXIF",
                                variant="secondary",
                            )

                df_overview = gr.Dataframe(
                    headers=["#", "連拍組", "狀態", "檔名", "遺址", "探坑", "層位", "現象", "日期", "關鍵字"],
                    interactive=False,
                    label="🕒 EXIF 時間軸總覽表（點擊任一列可直接切換至該張照片）",
                )

        gr.Markdown(
            "---\n"
            "*ArchFieldTagger (Route A) | 個人獨立開發之非商業學術與田野輔助工具，無償授權團隊內部非商業田野作業使用。*"
        )

        # ======================================================================
        # 內部回呼邏輯
        # ======================================================================
        def render_current(data: dict, jpath: str, proj: str, batch: str, cur_idx: int, status_filter: str, msg: str = ""):
            records = data.get("records", [])
            if not records:
                return (
                    data, jpath, proj, batch, 0, [], build_stats_markdown([], proj, batch), msg or "無紀錄",
                    None, "無資料", None, "", "", "", "", "", "", "", "", 1, []
                )

            cur_idx = max(0, min(cur_idx, len(records) - 1))
            r = records[cur_idx]
            m = r.get("manual", {})
            cnt = r.get("object_counts", {})
            cnt_str = (
                f"箱尺:{cnt.get('box_staff', 0)} 標竿:{cnt.get('survey_pole', 0)} "
                f"指北:{cnt.get('north_arrow', 0)} 字牌:{cnt.get('site_tag', 0)}"
            )

            meta_md = (
                f"**#{cur_idx + 1} / {len(records)}** ｜ 檔名：`{r.get('filename')}` ｜ "
                f"連拍組：**{r.get('burst_group')}** ｜ 狀態：**{r.get('review_status')}**\n\n"
                f"EXIF 時間：`{r.get('exif_time')}` ｜ OCR 信心度：`{r.get('ocr_conf', 0):.2f}` ｜ 物件：{cnt_str}"
            )
            orig_im = load_pil_resized(r.get("orig_img_path", ""), max_side=1280)
            tag_im = load_pil_resized(r.get("tag_crop_path", ""), max_side=840)
            rows, idx_map = build_table_rows(records, status_filter)

            return (
                data, jpath, proj, batch, cur_idx, idx_map,
                build_stats_markdown(records, proj, batch), msg,
                orig_im, meta_md, tag_im,
                m.get("site", ""), m.get("pit", ""), m.get("level", ""), m.get("date", ""),
                m.get("wall_face", ""), m.get("feature", ""),
                ", ".join(m.get("keywords", [])), m.get("note", ""),
                cur_idx + 1, rows,
            )

        review_outputs = [
            state_data, state_json_path, state_proj, state_batch, state_idx, state_idx_map,
            md_stats, txt_msg, img_orig, md_meta, img_tag,
            in_site, in_pit, in_level, in_date, in_wall, in_feat, in_keywords, in_note,
            num_jump, df_overview,
        ]

        # --- Tab 1：掃描、防呆與 OCR ---
        def on_run_ocr(folder_str, proj_sel, batch_custom, is_recursive, progress=gr.Progress()):
            cfg = load_config()
            idx_root = get_index_root(cfg)
            max_cap = int(cfg.get("max_images_per_batch", 300))

            img_dir = Path((folder_str or "").strip().strip('"'))
            if not img_dir.exists() or not img_dir.is_dir():
                return f"❌ 找不到資料夾，請檢查路徑是否正確：\n{img_dir}", gr.update(), gr.update()

            # 防呆 1 & 2：副檔名白名單 + 預設非遞迴
            it = img_dir.rglob("*") if is_recursive else img_dir.iterdir()
            img_files = sorted([
                p for p in it
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._")
            ])
            if not img_files:
                return f"⚠️ 此資料夾內找不到任何 JPG/PNG 照片（已略過非影像檔）：\n{img_dir}", gr.update(), gr.update()

            # 防呆 3：單次張數上限保護
            if len(img_files) > max_cap:
                return (
                    f"🛑 防呆攔截：偵測到 {len(img_files)} 張照片，超過單次上限 ({max_cap} 張)！\n"
                    f"請確認是否誤選上層年份/案件總資料夾（若確實需處理，請於 config.yaml 調高 max_images_per_batch）。",
                    gr.update(), gr.update(),
                )

            t0 = time.perf_counter()
            extractor, ocr_reader = get_models(cfg)
            parser = ConfigurableTagParser(cfg)
            batch_id = sanitize_name(batch_custom) if (batch_custom and batch_custom.strip()) else sanitize_name(img_dir.name)

            # 暫存切圖，等確定案件代碼後移至對應目錄
            tmp_crop_dir = idx_root / "_tmp_crops" / f"{batch_id}_{int(time.time())}"
            tmp_crop_dir.mkdir(parents=True, exist_ok=True)

            records = []
            detected_sites = []
            logs = [f"🚀 開始辨識：{img_dir}（共 {len(img_files)} 張 | 裝置：{extractor.device}）"]

            for idx, img_p in enumerate(img_files, 1):
                progress((idx, len(img_files)), desc=f"辨識中 {idx}/{len(img_files)}: {img_p.name}")
                exif_time = read_exif_datetime(img_p)
                det = extractor.process_image(img_p)
                rec_id = f"{batch_id}__{img_p.stem}"

                merged = {"site": "", "pit": "", "level": "", "wall_face": "", "feature": "", "date": "", "pit_system": ""}
                ocr_raw_all = {}
                ocr_conf = 0.0
                crop_filename = ""
                status = "NO_TAG"

                if det["ok"] and det["has_site_tag"]:
                    big_done = False
                    features = []
                    for t_item in det["tags"]:
                        ocr_res = run_dual_orientation_ocr(t_item, ocr_reader, parser)
                        p = ocr_res["parsed"]
                        if ocr_res["is_big"] and not big_done:
                            merged.update({k: p[k] for k in ("site", "pit", "level", "wall_face", "date", "pit_system")})
                            ocr_raw_all["big_tag"] = ocr_res["ocr_raw"]
                            ocr_conf = ocr_res["ocr_conf"]
                            crop_filename = f"{rec_id}_tag.jpg"
                            imwrite_unicode(tmp_crop_dir / crop_filename, ocr_res["warped_bgr"], quality=92)
                            big_done = True
                        elif not ocr_res["is_big"] and p.get("feature"):
                            features.append(p["feature"])
                            ocr_raw_all.setdefault("small_tags", []).append(ocr_res["ocr_raw"])

                    if features:
                        merged["feature"] = ";".join(dict.fromkeys(features))
                    if merged["site"]:
                        detected_sites.append(merged["site"])
                    status = "PENDING"

                records.append({
                    "record_id": rec_id,
                    "filename": img_p.name,
                    "orig_img_path": str(img_p),
                    "exif_time": exif_time,
                    "burst_group": "",
                    "object_counts": det.get("object_counts", {}),
                    "has_site_tag": det.get("has_site_tag", False),
                    "tag_crop_path": crop_filename,  # 稍後補全正式路徑
                    "ocr_conf": ocr_conf,
                    "ocr_raw": ocr_raw_all,
                    "auto_parsed": merged,
                    "manual": dict(merged, note="", keywords=[]),
                    "review_status": status,
                })

            assign_burst_groups(records, gap_sec=int(cfg.get("exif_burst_gap_sec", 180)))

            # 決定歸檔案件代碼
            if proj_sel and proj_sel != "(自動由 OCR 判斷)":
                project_key = sanitize_name(proj_sel)
            elif detected_sites:
                project_key = sanitize_name(Counter(detected_sites).most_common(1)[0][0])
            else:
                project_key = "UNASSIGNED"

            proj_dir = idx_root / project_key
            final_crop_dir = proj_dir / "cache_tag_crops" / batch_id
            final_crop_dir.mkdir(parents=True, exist_ok=True)

            for r in records:
                if r["tag_crop_path"]:
                    src_c = tmp_crop_dir / r["tag_crop_path"]
                    dst_c = final_crop_dir / r["tag_crop_path"]
                    if src_c.exists():
                        src_c.replace(dst_c)
                    r["tag_crop_path"] = str(dst_c)
            try:
                tmp_crop_dir.rmdir()
            except Exception:
                pass

            out_json = proj_dir / "daily" / f"{batch_id}.json"
            manifest = {
                "schema_version": "route_a_v1.1",
                "project_key": project_key,
                "batch_id": batch_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "source_dir": str(img_dir),
                "total_images": len(records),
                "records": records,
            }
            save_manifest_atomic(out_json, manifest)
            summary_csv = rebuild_project_summary_csv(proj_dir)

            elapsed = time.perf_counter() - t0
            logs.append(f"✅ 辨識完成！總耗時：{elapsed:.1f} 秒")
            logs.append(f"📁 歸檔案件：{project_key} ｜ 批次：{batch_id}")
            logs.append(f"💾 已寫入 JSON：{out_json}")
            logs.append(f"📊 已同步更新案件總表：{summary_csv}")
            logs.append("👉 請切換至「🏷️ 2. 總庫校對與清冊匯出」分頁，點擊「📂 載入批次」開始核對。")

            projs = list_projects(idx_root)
            batches = list_batches(idx_root, project_key)
            return (
                "\n".join(logs),
                gr.update(choices=projs, value=project_key),
                gr.update(choices=batches, value=batch_id),
            )

        # --- Tab 2：總庫切換與校對 ---
        def on_refresh_repo():
            idx_root = get_index_root(load_config())
            projs = list_projects(idx_root)
            p0 = projs[0] if projs else None
            batches = list_batches(idx_root, p0) if p0 else []
            b0 = batches[0] if batches else None
            return gr.update(choices=projs, value=p0), gr.update(choices=batches, value=b0)

        def on_project_change(proj_key):
            idx_root = get_index_root(load_config())
            batches = list_batches(idx_root, proj_key)
            b0 = batches[0] if batches else None
            return gr.update(choices=batches, value=b0)

        def on_load_batch(proj_key, batch_id, status_filter):
            if not proj_key or not batch_id:
                return render_current({}, "", "", "", 0, status_filter, "⚠️ 請先選擇案件與批次")
            idx_root = get_index_root(load_config())
            jpath = idx_root / proj_key / "daily" / f"{batch_id}.json"
            if not jpath.exists():
                return render_current({}, "", proj_key, batch_id, 0, status_filter, f"❌ 找不到檔案：{jpath}")
            data = json.loads(jpath.read_text(encoding="utf-8"))
            return render_current(data, str(jpath), proj_key, batch_id, 0, status_filter, f"✅ 已載入 {proj_key} / {batch_id}（共 {len(data.get('records', []))} 張）")

        def _commit_and_sync(jpath_str: str, data: dict):
            jp = Path(jpath_str)
            save_manifest_atomic(jp, data)
            rebuild_project_summary_csv(jp.parent.parent)

        def _parse_kw(kw_str: str) -> list[str]:
            return [k.strip() for k in kw_str.replace("，", ",").split(",") if k.strip()]

        def on_save_and_next(jpath, data, proj, batch, cur_idx, status_filter, site, pit, level, date, wall, feat, kw, note):
            records = data.get("records", [])
            if not records:
                return render_current(data, jpath, proj, batch, cur_idx, status_filter, "⚠️ 尚未載入資料")
            r = records[cur_idx]
            r["manual"].update({
                "site": site.strip(), "pit": pit.strip(), "level": level.strip(),
                "date": date.strip(), "wall_face": wall.strip(), "feature": feat.strip(),
                "keywords": _parse_kw(kw), "note": note.strip(),
            })
            r["review_status"] = "REVIEWED"
            _commit_and_sync(jpath, data)
            nxt = min(cur_idx + 1, len(records) - 1)
            return render_current(data, jpath, proj, batch, nxt, status_filter, f"💾 已儲存 #{cur_idx + 1} 並同步更新 project_summary.csv")

        def on_apply_burst(jpath, data, proj, batch, cur_idx, status_filter, site, pit, level, date, wall, feat, kw, note):
            records = data.get("records", [])
            if not records:
                return render_current(data, jpath, proj, batch, cur_idx, status_filter, "⚠️ 尚未載入資料")
            grp = records[cur_idx].get("burst_group")
            cnt = 0
            for r in records:
                if r.get("burst_group") == grp:
                    r["manual"].update({
                        "site": site.strip(), "pit": pit.strip(), "level": level.strip(),
                        "date": date.strip(), "wall_face": wall.strip(), "feature": feat.strip(),
                    })
                    if kw.strip():
                        r["manual"]["keywords"] = _parse_kw(kw)
                    r["review_status"] = "REVIEWED"
                    cnt += 1
            _commit_and_sync(jpath, data)
            return render_current(data, jpath, proj, batch, cur_idx, status_filter, f"📋 已套用至連拍組 {grp}（共 {cnt} 張）並更新總表")

        def on_apply_range(jpath, data, proj, batch, cur_idx, status_filter, a_no, b_no, site, pit, level, date, wall, feat, kw):
            records = data.get("records", [])
            if not records:
                return render_current(data, jpath, proj, batch, cur_idx, status_filter, "⚠️ 尚未載入資料")
            s_i = max(0, min(int(a_no or 1), int(b_no or 1)) - 1)
            e_i = min(len(records) - 1, max(int(a_no or 1), int(b_no or 1)) - 1)
            for i in range(s_i, e_i + 1):
                records[i]["manual"].update({
                    "site": site.strip(), "pit": pit.strip(), "level": level.strip(),
                    "date": date.strip(), "wall_face": wall.strip(), "feature": feat.strip(),
                })
                if kw.strip():
                    records[i]["manual"]["keywords"] = _parse_kw(kw)
                records[i]["review_status"] = "REVIEWED"
            _commit_and_sync(jpath, data)
            return render_current(data, jpath, proj, batch, cur_idx, status_filter, f"↔️ 已套用至 #{s_i + 1}～#{e_i + 1} 並更新總表")

        def on_apply_day_site(jpath, data, proj, batch, cur_idx, status_filter, site, date):
            records = data.get("records", [])
            if not records:
                return render_current(data, jpath, proj, batch, cur_idx, status_filter, "⚠️ 尚未載入資料")
            for r in records:
                if site.strip():
                    r["manual"]["site"] = site.strip()
                if date.strip():
                    r["manual"]["date"] = date.strip()
            _commit_and_sync(jpath, data)
            return render_current(data, jpath, proj, batch, cur_idx, status_filter, f"📅 已統一本日 {len(records)} 張的遺址與日期並更新總表")

        def on_write_xp_keywords(jpath, data, proj, batch, cur_idx, status_filter):
            records = data.get("records", [])
            if not records:
                return render_current(data, jpath, proj, batch, cur_idx, status_filter, "⚠️ 尚未載入資料")

            ok_cnt, skip_cnt, err_cnt = 0, 0, 0
            last_err = ""

            for r in records:
                m = r.get("manual") or {}
                a = r.get("auto") or {}
                site_v = m.get("site") or a.get("site") or ""
                pit_v = m.get("pit") or a.get("pit") or ""
                lvl_v = m.get("level") or a.get("level") or ""
                feat_v = m.get("feature") or a.get("feature") or ""

                kw_str = build_xp_keywords(site_v, pit_v, lvl_v, feat_v)
                r["xp_keywords"] = kw_str  # 同步寫入 JSON 與總表紀錄

                img_path = r.get("src_path") or r.get("orig_path") or r.get("orig_img_path") or r.get("file_path") or ""
                if not kw_str or not img_path or not img_path.lower().endswith((".jpg", ".jpeg")):
                    skip_cnt += 1
                    continue

                try:
                    write_xp_keywords_to_jpeg(img_path, kw_str)
                    ok_cnt += 1
                except Exception as e:
                    err_cnt += 1
                    last_err = f"{Path(img_path).name}: {e}"

            _commit_and_sync(jpath, data)
            msg = f"🏷️ XPKeywords 寫入完成：成功 {ok_cnt} 張、略過 {skip_cnt} 張"
            if err_cnt:
                msg += f"、失敗 {err_cnt} 張（{last_err}）"
            return render_current(data, jpath, proj, batch, cur_idx, status_filter, msg)

        def on_table_select(data, jpath, proj, batch, idx_map, status_filter, evt: gr.SelectData):
            row_i = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
            t_idx = idx_map[row_i] if 0 <= row_i < len(idx_map) else 0
            return render_current(data, jpath, proj, batch, t_idx, status_filter, f"🖱️ 已切換至第 {t_idx + 1} 張")

        # 綁定事件
        btn_run_ocr.click(
            on_run_ocr,
            [in_folder_path, in_project_select, in_batch_name, chk_recursive],
            [txt_scan_log, ddl_project, ddl_batch],
        )
        btn_refresh_repo.click(on_refresh_repo, None, [ddl_project, ddl_batch])
        ddl_project.change(on_project_change, [ddl_project], [ddl_batch])
        btn_load_batch.click(on_load_batch, [ddl_project, ddl_batch, ddl_filter], review_outputs)
        ddl_filter.change(
            lambda d, j, p, b, i, f: render_current(d, j, p, b, i, f, f"🔍 篩選：{f}"),
            [state_data, state_json_path, state_proj, state_batch, state_idx, ddl_filter],
            review_outputs,
        )
        btn_prev.click(
            lambda d, j, p, b, i, f: render_current(d, j, p, b, i - 1, f),
            [state_data, state_json_path, state_proj, state_batch, state_idx, ddl_filter],
            review_outputs,
        )
        btn_next.click(
            lambda d, j, p, b, i, f: render_current(d, j, p, b, i + 1, f),
            [state_data, state_json_path, state_proj, state_batch, state_idx, ddl_filter],
            review_outputs,
        )
        btn_jump.click(
            lambda d, j, p, b, no, f: render_current(d, j, p, b, int(no or 1) - 1, f),
            [state_data, state_json_path, state_proj, state_batch, num_jump, ddl_filter],
            review_outputs,
        )
        df_overview.select(
            on_table_select,
            [state_data, state_json_path, state_proj, state_batch, state_idx_map, ddl_filter],
            review_outputs,
        )

        form_in = [in_site, in_pit, in_level, in_date, in_wall, in_feat, in_keywords, in_note]
        base_in = [state_json_path, state_data, state_proj, state_batch, state_idx, ddl_filter]
        btn_save_next.click(on_save_and_next, [*base_in, *form_in], review_outputs)
        btn_apply_burst.click(on_apply_burst, [*base_in, *form_in], review_outputs)
        btn_apply_range.click(
            on_apply_range,
            [*base_in, num_range_a, num_range_b, in_site, in_pit, in_level, in_date, in_wall, in_feat, in_keywords],
            review_outputs,
        )
        btn_apply_day_site.click(on_apply_day_site, [*base_in, in_site, in_date], review_outputs)
        btn_write_xp_keywords.click(on_write_xp_keywords, base_in, review_outputs)
    return demo


if __name__ == "__main__":
    app = create_app()
    # 辦公室區網多人連線時，將 server_name 改為 "0.0.0.0" 即可
    app.launch(server_name="127.0.0.1", server_port=7862, inbrowser=True)
import difflib
import json
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import easyocr
import numpy as np
import yaml
from PIL import Image, ExifTags

from step1_obb_tag_extractor import (
    ArchOBBTagExtractor,
    SITE_TAG_SPEC,
    imwrite_unicode,
    m3_normalize_single_row,
)

# ==============================================================================
# 1. OCR 常見易混淆字元校正工具
# ==============================================================================
def _to_digits(text: str) -> str:
    mapping = {
        "I": "1", "L": "1", "T": "1", "|": "1", "[": "1", "]": "1", "\\": "1", "/": "1",
        "P": "0", "D": "0", "O": "0", "Q": "0", "U": "0",
        "S": "5", "J": "5", "G": "6", "B": "8", "Z": "2", "A": "4", "Y": "9", "V": "7",
    }
    return "".join(mapping.get(c, c) for c in text)


def _to_letters(text: str) -> str:
    mapping = {
        "1": "I", "|": "I", "\\": "I", "/": "I", "[": "I", "]": "I",
        "0": "O", "5": "S", "2": "S", "8": "B", "3": "B", ")": "D", "6": "G", "4": "A",
    }
    return "".join(mapping.get(c, c) for c in text)


# ==============================================================================
# 2. 讀取 EXIF 拍攝時間與連拍分組
# ==============================================================================
def read_exif_datetime(img_path: Path) -> str:
    """讀取照片 EXIF DateTimeOriginal，失敗時退回檔案修改時間。"""
    try:
        with Image.open(img_path) as im:
            exif = im.getexif()
            if exif:
                for tag_id, val in exif.items():
                    if ExifTags.TAGS.get(tag_id) in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                        dt_str = str(val).strip()
                        # 標準 EXIF 格式 "YYYY:MM:DD HH:MM:SS"
                        dt = datetime.strptime(dt_str[:19], "%Y:%m:%d %H:%M:%S")
                        return dt.isoformat(timespec="seconds")
    except Exception:
        pass
    return datetime.fromtimestamp(img_path.stat().st_mtime).isoformat(timespec="seconds")


def assign_burst_groups(records: list[dict], gap_sec: int = 180) -> None:
    """依 EXIF 時間排序並標記連拍分組編號 (G001, G002...)。"""
    records.sort(key=lambda r: (r["exif_time"], r["filename"]))
    group_idx = 0
    prev_dt = None
    for rec in records:
        cur_dt = datetime.fromisoformat(rec["exif_time"])
        if prev_dt is None or abs((cur_dt - prev_dt).total_seconds()) > gap_sec:
            group_idx += 1
        rec["burst_group"] = f"G{group_idx:03d}"
        prev_dt = cur_dt


# ==============================================================================
# 3. 外部化規則解析引擎（完全由 config.yaml 驅動）
# ==============================================================================
class ConfigurableTagParser:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.known_sites = cfg.get("known_sites") or []
        self.fuzzy_th = float(cfg.get("site_fuzzy_threshold", 0.72))
        self.strict = bool(cfg.get("strict_unit_regex", True))
        self.rx = cfg.get("regex_rules", {})
        self.wall_map = cfg.get("wall_dir_map", {"NW": "北牆", "EW": "東牆", "WW": "西牆", "SW": "南牆"})

    def parse_site_code(self, raw_site_text: str) -> str:
        raw_text = str(raw_site_text).upper().replace(" ", "").replace("─", "-")
        clean_text = re.sub(r"[^\w\-]", "", raw_text)
        if not clean_text:
            return ""

        if self.known_sites:
            alnum_raw = re.sub(r"[^A-Z0-9]", "", clean_text)
            if len(alnum_raw) >= 5:
                head4 = "".join(
                    {"T": "1", "7": "1", "F": "1", "I": "1", "L": "1", "O": "0", "Q": "0", "U": "0"}.get(c, c)
                    for c in alnum_raw[:4]
                )
                reconstructed = head4 + alnum_raw[4:]
                best_site, best_sim = None, 0.0
                for ks in self.known_sites:
                    sim = difflib.SequenceMatcher(None, reconstructed, ks.replace("-", "")).ratio()
                    if sim > best_sim:
                        best_sim, best_site = sim, ks
                if best_sim >= self.fuzzy_th:
                    return best_site

        m_strict = re.match(self.rx.get("site_strict", ""), clean_text)
        if m_strict:
            prefix = "".join(
                {"T": "1", "7": "1", "F": "1", "I": "1", "L": "1", "O": "0", "Q": "0", "U": "0"}.get(c, c)
                for c in m_strict.group(1)
            )
            main_part = _to_letters(m_strict.group(2))
            suffix = m_strict.group(3)
            return f"{prefix}-{main_part}-{_to_digits(suffix)}" if suffix else f"{prefix}-{main_part}"

        m_loose = re.match(self.rx.get("site_loose", ""), clean_text)
        if m_loose:
            prefix = _to_digits(m_loose.group(1))
            main_part = _to_letters(m_loose.group(2))
            suffix = m_loose.group(3)
            return f"{prefix}-{main_part}-{_to_digits(suffix)}" if suffix else f"{prefix}-{main_part}"

        return clean_text if len(clean_text) >= 4 else ""

    def parse_fields(self, ocr_raw: dict, is_big: bool) -> dict:
        if not self.strict:
            if is_big:
                return {
                    "site": ocr_raw.get("site", {}).get("text", "").strip(),
                    "pit": ocr_raw.get("pit", {}).get("text", "").strip(),
                    "level": ocr_raw.get("level", {}).get("text", "").strip(),
                    "wall_face": "",
                    "feature": "",
                    "date": re.sub(r"\s+", "", ocr_raw.get("date", {}).get("text", "")),
                    "pit_system": "通用模式",
                }
            return {
                "site": "", "pit": "", "level": "", "wall_face": "",
                "feature": ocr_raw.get("small_group", {}).get("text", "").strip(),
                "date": "", "pit_system": "通用模式",
            }

        res = {"site": "", "pit": "", "level": "", "wall_face": "", "feature": "", "date": "", "pit_system": "未知"}
        if is_big:
            res["site"] = self.parse_site_code(ocr_raw.get("site", {}).get("text", ""))

            raw_pit = ocr_raw.get("pit", {}).get("text", "").upper().replace(" ", "")
            grid_m = re.search(self.rx.get("pit_grid", ""), raw_pit)
            if grid_m:
                c1 = _to_letters(grid_m.group(1)[0])
                c2 = _to_digits(grid_m.group(1)[1])
                if c1 in ("N", "M", "J") and c2 == "4":
                    c1 = "D"
                t_num = _to_digits(grid_m.group(2))
                p_num = _to_digits(grid_m.group(3))
                if len(p_num) == 2 and p_num.startswith("1"):
                    p_num = p_num[1:]
                res["pit"] = f"{c1}{c2}-T{t_num}P{p_num}"
                res["pit_system"] = "方格系統"
            else:
                ng_m = re.search(self.rx.get("pit_nongrid", ""), re.sub(r"[^A-Z0-9]", "", raw_pit))
                if ng_m:
                    res["pit"] = f"P{_to_digits(ng_m.group(1))}"
                    res["pit_system"] = "非方格系統"

            raw_l3 = re.sub(r"[^A-Z0-9]", "", ocr_raw.get("level", {}).get("text", "").upper())
            wall_m = re.search(self.rx.get("wall_face", ""), raw_l3)
            if wall_m:
                d1 = wall_m.group(1).replace("V", "W").replace("M", "W")
                d2 = wall_m.group(2).replace("V", "W").replace("M", "W")
                wcode = f"{d1}{d2}"
                if wcode in self.wall_map:
                    res["wall_face"] = f"{wcode} ({self.wall_map[wcode]})"
                    res["level"] = wcode
            if not res["wall_face"]:
                lv_m = re.search(self.rx.get("level_code", ""), raw_l3)
                if lv_m:
                    num = _to_digits(lv_m.group(2))
                    if len(num) == 3 and num.startswith("1"):
                        num = num[1:]
                    res["level"] = f"L{num}"
                elif re.match(r"^\d{1,3}$", raw_l3):
                    res["level"] = f"L{raw_l3}"

            raw_date = re.sub(r"[^A-Z0-9\|]", "", ocr_raw.get("date", {}).get("text", "").upper())
            date_m = re.search(self.rx.get("date_code", ""), _to_digits(raw_date))
            if date_m:
                res["date"] = date_m.group(1)
        else:
            raw_small = ocr_raw.get("small_group", {}).get("text", "").upper().replace(" ", "")
            phenoms = re.findall(self.rx.get("feature_code", ""), raw_small)
            if phenoms:
                res["feature"] = ";".join(_to_letters(p[0]) + _to_digits(p[1]) for p in phenoms)

        return res


# ==============================================================================
# 4. 0° / 180° 雙向 OCR 辨識與翻正
# ==============================================================================
def run_dual_orientation_ocr(tag_item: dict, ocr_reader, parser: ConfigurableTagParser) -> dict:
    warped_bgr = tag_item["warped_bgr"]
    warped_red = warped_bgr[:, :, 2]
    is_big = tag_item["is_big"]
    th, tw = warped_red.shape[:2]

    best_out = None
    best_score = (-1, -1.0)

    for deg in (0, 180):
        cur_red = warped_red if deg == 0 else cv2.rotate(warped_red, cv2.ROTATE_180)
        ocr_raw = {}

        if is_big:
            xm0 = int(tw * SITE_TAG_SPEC["big_marker"]["x_margin"][0])
            xm1 = int(tw * SITE_TAG_SPEC["big_marker"]["x_margin"][1])
            for zone, (ys, ye) in SITE_TAG_SPEC["big_marker"]["slot_zones"].items():
                row_clean = m3_normalize_single_row(cur_red[int(th * ys):int(th * ye), xm0:xm1])
                crop_pad = cv2.copyMakeBorder(row_clean, 16, 16, 22, 22, cv2.BORDER_CONSTANT, value=255)
                res_l = ocr_reader.readtext(crop_pad, detail=1)
                txt = " ".join(r[1] for r in res_l)
                cf = float(np.mean([r[2] for r in res_l])) if res_l else 0.0
                ocr_raw[zone] = {"text": txt, "conf": round(cf, 4)}
        else:
            small_clean = m3_normalize_single_row(cur_red[int(th * 0.08):int(th * 0.92), int(tw * 0.03):int(tw * 0.97)])
            crop_pad = cv2.copyMakeBorder(small_clean, 16, 16, 22, 22, cv2.BORDER_CONSTANT, value=255)
            res_l = ocr_reader.readtext(crop_pad, detail=1)
            txt = " ".join(r[1] for r in res_l)
            cf = float(np.mean([r[2] for r in res_l])) if res_l else 0.0
            ocr_raw["small_group"] = {"text": txt, "conf": round(cf, 4)}

        parsed = parser.parse_fields(ocr_raw, is_big=is_big)
        valid_cnt = sum(1 for k in ("site", "pit", "level", "date", "feature") if parsed.get(k))
        avg_cf = float(np.mean([v["conf"] for v in ocr_raw.values()])) if ocr_raw else 0.0

        if (valid_cnt, avg_cf) > best_score:
            best_score = (valid_cnt, avg_cf)
            best_bgr = warped_bgr if deg == 0 else cv2.rotate(warped_bgr, cv2.ROTATE_180)
            best_out = {
                "is_big": is_big,
                "rot_deg": deg,
                "ocr_conf": round(avg_cf, 4),
                "ocr_raw": ocr_raw,
                "parsed": parsed,
                "warped_bgr": best_bgr,
            }
    return best_out


# ==============================================================================
# 5. 批次主流程：掃描資料夾 -> OCR -> 產出 daily_manifest.json
# ==============================================================================
def run_batch_ocr_to_json(
    img_dir: Path,
    out_dir: Path,
    obb_weights: Path,
    config_path: Path,
    limit: int | None = None,
) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parser = ConfigurableTagParser(cfg)
    extractor = ArchOBBTagExtractor(obb_weights, imgsz=1024, conf=0.25)
    ocr_reader = easyocr.Reader(["en"], gpu=(extractor.device != "cpu"), verbose=False)

    crop_dir = out_dir / "cache_tag_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if limit:
        img_files = img_files[:limit]

    print(f"🚀 啟動路線 A Step 2 批次 OCR | 裝置: {extractor.device} | 張數: {len(img_files)}")
    print("-" * 105)

    t0 = time.perf_counter()
    records = []

    for idx, img_p in enumerate(img_files, 1):
        exif_time = read_exif_datetime(img_p)
        det = extractor.process_image(img_p)
        rec_id = img_p.stem

        merged = {"site": "", "pit": "", "level": "", "wall_face": "", "feature": "", "date": "", "pit_system": ""}
        ocr_raw_all = {}
        ocr_conf = 0.0
        tag_crop_path = ""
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
                    crop_p = crop_dir / f"{rec_id}_tag.jpg"
                    imwrite_unicode(crop_p, ocr_res["warped_bgr"], quality=92)
                    tag_crop_path = str(crop_p)
                    big_done = True
                elif not ocr_res["is_big"] and p.get("feature"):
                    features.append(p["feature"])
                    ocr_raw_all.setdefault("small_tags", []).append(ocr_res["ocr_raw"])

            if features:
                merged["feature"] = ";".join(dict.fromkeys(features))
            status = "PENDING"

        records.append({
            "record_id": rec_id,
            "filename": img_p.name,
            "orig_img_path": str(img_p),
            "exif_time": exif_time,
            "burst_group": "",
            "object_counts": det.get("object_counts", {}),
            "has_site_tag": det.get("has_site_tag", False),
            "tag_crop_path": tag_crop_path,
            "ocr_conf": ocr_conf,
            "ocr_raw": ocr_raw_all,
            "auto_parsed": merged,
            # manual 區塊預填自動解析結果，供 Step 3 人工校對介面直接修改與覆寫
            "manual": dict(merged, note="", keywords=[]),
            "review_status": status,  # NO_TAG | PENDING | REVIEWED
        })

        tag_summary = f"{merged['site']} | {merged['pit']} | {merged['level']} | {merged['date']}" if status == "PENDING" else "無字牌"
        feat_str = f" [現象:{merged['feature']}]" if merged["feature"] else ""
        print(f"[{idx:>3}/{len(img_files)}] {img_p.name:<24} | {status:<7} | {tag_summary}{feat_str}")

    assign_burst_groups(records, gap_sec=int(cfg.get("exif_burst_gap_sec", 180)))

    manifest = {
        "schema_version": "route_a_v1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(img_dir),
        "total_images": len(records),
        "records": records,
    }
    out_json = out_dir / "daily_manifest.json"
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 105)
    print(f"✅ Step 2 完成！總耗時: {time.perf_counter() - t0:.2f}s | 輸出 JSON: {out_json}")
    return out_json

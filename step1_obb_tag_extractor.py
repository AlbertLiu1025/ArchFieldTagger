import time
import cv2
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO

# ==============================================================================
# 1. 路線 A 專用設定（移植自 geometry_utils.py 模組三定案規格）
# ==============================================================================
OBB_CLASS_NAMES = {
    0: "box_staff",
    1: "survey_pole",
    2: "north_arrow",
    3: "site_tag",
}

SITE_TAG_SPEC = {
    "big_marker": {
        "phys_cm": (28.0, 18.0),
        "target_size": (840, 540),
        "slot_zones": {
            "site":  (0.040, 0.250),
            "pit":   (0.270, 0.480),
            "level": (0.510, 0.720),
            "date":  (0.750, 0.960),
        },
        "x_margin": (0.015, 0.985),
    },
    "small_marker": {
        "ratio_map": {
            1.32: (396, 300),
            1.97: (591, 300),
            2.63: (789, 300),
            3.29: (987, 300),
        }
    },
}


# ==============================================================================
# 2. 基礎影像讀寫與模組三核心函式（完整移植自 geometry_utils.py）
# ==============================================================================
def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        buf.tofile(str(path))


def m3_refine_blue_plate_corners(img_bgr: np.ndarray, obb_pts_4x2: np.ndarray):
    """利用藍色背板 (B - R) 精準鎖定真實四角點，消除 YOLO 框選偏移與透視梯形變形"""
    rect = cv2.minAreaRect(obb_pts_4x2.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float32)
    s = box.sum(axis=1)
    diff = np.diff(box, axis=1)
    ordered = np.array(
        [box[np.argmin(s)], box[np.argmin(diff)], box[np.argmax(s)], box[np.argmax(diff)]],
        dtype=np.float32,
    )

    w_top = np.linalg.norm(ordered[1] - ordered[0])
    h_left = np.linalg.norm(ordered[3] - ordered[0])
    if w_top < h_left:
        ordered = np.array([ordered[3], ordered[0], ordered[1], ordered[2]], dtype=np.float32)
        ratio = h_left / (w_top + 1e-6)
    else:
        ratio = w_top / (h_left + 1e-6)

    center = np.mean(ordered, axis=0)
    expanded_pts = center + (ordered - center) * 1.14
    x_min = max(0, int(np.floor(np.min(expanded_pts[:, 0]))))
    y_min = max(0, int(np.floor(np.min(expanded_pts[:, 1]))))
    x_max = min(img_bgr.shape[1], int(np.ceil(np.max(expanded_pts[:, 0]))))
    y_max = min(img_bgr.shape[0], int(np.ceil(np.max(expanded_pts[:, 1]))))

    if (x_max - x_min) < 25 or (y_max - y_min) < 20:
        return ordered, float(ratio)

    roi = img_bgr[y_min:y_max, x_min:x_max].astype(np.float32)
    blue_diff = roi[:, :, 0] - roi[:, :, 2]  # B - R 凸顯藍色塑膠背板
    _, blue_mask = cv2.threshold(
        np.clip(blue_diff, 0, 255).astype(np.uint8),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    cnts, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c_max = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c_max) > (x_max - x_min) * (y_max - y_min) * 0.35:
            peri = cv2.arcLength(c_max, True)
            approx = cv2.approxPolyDP(c_max, 0.03 * peri, True)
            pts_local = (
                approx.reshape(4, 2).astype(np.float32)
                if len(approx) == 4
                else cv2.boxPoints(cv2.minAreaRect(c_max)).astype(np.float32)
            )
            pts_global = pts_local + np.array([x_min, y_min], dtype=np.float32)
            s2 = pts_global.sum(axis=1)
            diff2 = np.diff(pts_global, axis=1)
            ord2 = np.array(
                [pts_global[np.argmin(s2)], pts_global[np.argmin(diff2)], pts_global[np.argmax(s2)], pts_global[np.argmax(diff2)]],
                dtype=np.float32,
            )
            w2 = np.linalg.norm(ord2[1] - ord2[0])
            h2 = np.linalg.norm(ord2[3] - ord2[0])
            if w2 < h2:
                ord2 = np.array([ord2[3], ord2[0], ord2[1], ord2[2]], dtype=np.float32)
                ratio2 = h2 / (w2 + 1e-6)
            else:
                ratio2 = w2 / (h2 + 1e-6)
            if 0.5 < ratio2 < 4.0:
                return ord2, float(ratio2)

    return ordered, float(ratio)


def m3_normalize_single_row(red_row_crop: np.ndarray) -> np.ndarray:
    """逐行獨立紅通道反相與局部對比度淨化，完整保留左右字元並移除上下溝槽黑線"""
    inv = 255.0 - red_row_crop.astype(np.float32)
    h, w = inv.shape
    core = inv[int(h * 0.22):int(h * 0.78), int(w * 0.03):int(w * 0.97)]
    p_black = float(np.percentile(core, 3))
    p_white = float(np.percentile(core, 62))
    if p_white - p_black < 18.0:
        p_white = p_black + 18.0

    stretched = np.clip((inv - p_black) / (p_white - p_black) * 255.0, 0, 255).astype(np.uint8)
    _, fg = cv2.threshold(stretched, 185, 255, cv2.THRESH_BINARY_INV)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    for lbl in range(1, num_l):
        x, y, bw, bh, area = stats[lbl]
        is_top_or_bot_groove = ((y <= 1) or (y + bh >= h - 1)) and (bh < h * 0.30)
        is_wide_line = (bw > w * 0.55) and (bh < h * 0.22)
        if is_top_or_bot_groove or is_wide_line or area < 8:
            stretched[labels == lbl] = 255
    return stretched


# ==============================================================================
# 3. 路線 A 核心偵測器（僅載入 YOLO-OBB + 模組三拉正淨化）
# ==============================================================================
class ArchOBBTagExtractor:
    def __init__(self, obb_weights: str | Path, imgsz: int = 1024, conf: float = 0.25):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (無 CUDA)"
        self.weights_path = Path(obb_weights)
        assert self.weights_path.exists(), f"找不到 YOLO-OBB 權重檔: {self.weights_path}"
        self.model = YOLO(str(self.weights_path))
        self.imgsz = imgsz
        self.conf = conf

    def process_image(self, img_path: Path) -> dict:
        t0 = time.perf_counter()
        img_bgr = imread_unicode(img_path)
        t_read = time.perf_counter() - t0
        if img_bgr is None:
            return {"ok": False, "error": "IMAGE_READ_FAIL", "img_path": str(img_path)}

        t1 = time.perf_counter()
        res = self.model.predict(
            source=img_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=0.80,
            device=self.device,
            verbose=False,
        )[0]
        t_infer = time.perf_counter() - t1

        counts = {name: 0 for name in OBB_CLASS_NAMES.values()}
        tag_results = []
        red_channel = img_bgr[:, :, 2]

        if res.obb is not None and len(res.obb) > 0:
            for i in range(len(res.obb)):
                c_id = int(res.obb.cls[i].item())
                cname = OBB_CLASS_NAMES.get(c_id)
                if cname:
                    counts[cname] += 1
                if c_id != 3:
                    continue

                yolo_conf = float(res.obb.conf[i].item())
                pts_raw = res.obb.xyxyxyxy[i].cpu().numpy().astype(np.float32)
                ordered_pts, ratio = m3_refine_blue_plate_corners(img_bgr, pts_raw)
                area_px = float(cv2.contourArea(ordered_pts))
                is_big = area_px >= 12000.0

                if is_big:
                    tw, th = SITE_TAG_SPEC["big_marker"]["target_size"]
                else:
                    r_map = SITE_TAG_SPEC["small_marker"]["ratio_map"]
                    best_r = min(r_map.keys(), key=lambda r: abs(r - ratio))
                    tw, th = r_map[best_r]

                dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(ordered_pts, dst)
                warped_bgr = cv2.warpPerspective(img_bgr, M, (tw, th), flags=cv2.INTER_CUBIC)
                warped_red = cv2.warpPerspective(red_channel, M, (tw, th), flags=cv2.INTER_CUBIC)

                slots = {}
                if is_big:
                    xm0 = int(tw * SITE_TAG_SPEC["big_marker"]["x_margin"][0])
                    xm1 = int(tw * SITE_TAG_SPEC["big_marker"]["x_margin"][1])
                    row_vis_list = []
                    for zone, (ys, ye) in SITE_TAG_SPEC["big_marker"]["slot_zones"].items():
                        row_clean = m3_normalize_single_row(warped_red[int(th * ys):int(th * ye), xm0:xm1])
                        slots[zone] = row_clean
                        row_vis_list.append(cv2.copyMakeBorder(row_clean, 4, 4, xm0, tw - xm1, cv2.BORDER_CONSTANT, value=235))
                    clean_gray = np.vstack(row_vis_list)
                else:
                    small_clean = m3_normalize_single_row(warped_red[int(th * 0.08):int(th * 0.92), int(tw * 0.03):int(tw * 0.97)])
                    slots["small_group"] = small_clean
                    clean_gray = cv2.resize(small_clean, (tw, th))

                tag_results.append({
                    "is_big": is_big,
                    "yolo_conf": round(yolo_conf, 4),
                    "area_px": round(area_px, 1),
                    "warped_bgr": warped_bgr,
                    "clean_gray": clean_gray,
                    "slots": slots,
                })

        # 大字牌優先，再依面積排序
        tag_results.sort(key=lambda x: (x["is_big"], x["area_px"]), reverse=True)

        return {
            "ok": True,
            "img_path": str(img_path),
            "has_site_tag": len(tag_results) > 0,
            "object_counts": counts,
            "tags": tag_results,
            "t_read": t_read,
            "t_infer": t_infer,
        }


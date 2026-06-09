import os
import re
import glob
import csv
import argparse
import math
import shutil
import time
from collections import defaultdict

import numpy as np
import cv2
import torch
from tqdm import tqdm
from ultralytics import YOLO


def natural_key(path: str):
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)
    return d


def color_from_id(track_id: int):
    x = (track_id * 123457) & 0xFFFFFFFF
    b = 50 + (x % 206)
    g = 50 + ((x >> 8) % 206)
    r = 50 + ((x >> 16) % 206)
    return int(b), int(g), int(r)


def draw_boxes_with_id_only(
    img_bgr: np.ndarray,
    xyxy: np.ndarray,
    track_ids: np.ndarray,
    thickness: int = 5,         # bbox枠太さ
    font_scale: float = 0.4,     # ID文字サイズ（小さめ）
    font_thickness: int = 1,
):
    h, w = img_bgr.shape[:2]

    for (x1, y1, x2, y2), tid in zip(xyxy, track_ids):
        x1i = int(max(0, min(w - 1, round(x1))))
        y1i = int(max(0, min(h - 1, round(y1))))
        x2i = int(max(0, min(w - 1, round(x2))))
        y2i = int(max(0, min(h - 1, round(y2))))

        color = color_from_id(int(tid))
        cv2.rectangle(img_bgr, (x1i, y1i), (x2i, y2i), color, thickness)

        text = f"{int(tid)}"  # IDだけ
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )

        tx = x1i
        ty = max(0, y1i - 2)
        bg_y1 = max(0, ty - th - baseline - 2)
        bg_y2 = ty
        bg_x2 = min(w - 1, tx + tw + 4)

        cv2.rectangle(img_bgr, (tx, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            img_bgr, text, (tx + 2, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness,
            lineType=cv2.LINE_AA
        )

    return img_bgr


def contrast_stretch_0_75_to_255(img_u8: np.ndarray, in_max: int = 75) -> np.ndarray:
    """
    8bit画像(0-255)に対し、[0, in_max] を [0,255] に線形拡大し、
    in_max超は 255 に飽和させる。
    """
    x = img_u8.astype(np.float32)
    x = np.clip(x, 0, float(in_max)) * (255.0 / float(in_max))
    return x.astype(np.uint8)


def apply_contrast(img_bgr: np.ndarray, in_max: int = 75) -> np.ndarray:
    """
    グレースケールとしてコントラスト補正してから 3ch に戻す。
    入力が元々グレー(BGRでも3ch)想定で、挙動が安定する。
    """
    if img_bgr.ndim == 2:
        g = img_bgr
    else:
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    g2 = contrast_stretch_0_75_to_255(g, in_max=in_max)
    return cv2.cvtColor(g2, cv2.COLOR_GRAY2BGR)


def open_append_writer(path: str, fieldnames: list[str]):
    """
    追記モードで CSV を開き、空ファイルならヘッダを書く。
    """
    is_new = (not os.path.exists(path)) or (os.path.getsize(path) == 0)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    if is_new:
        w.writeheader()
    return f, w


def component_for_particle(binary: np.ndarray, center_x: float, center_y: float):
    nlabels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if nlabels <= 1:
        return None

    cx = int(round(center_x))
    cy = int(round(center_y))
    if 0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1]:
        label = int(labels[cy, cx])
        if label > 0:
            return label, stats[label], centroids[label]

    best = None
    best_score = None
    roi_area = binary.shape[0] * binary.shape[1]
    for label in range(1, nlabels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < 2 or area > roi_area * 0.75:
            continue
        mx, my = centroids[label]
        dist2 = (mx - center_x) ** 2 + (my - center_y) ** 2
        score = dist2 / max(area, 1.0)
        if best_score is None or score < best_score:
            best = (label, stats[label], centroids[label])
            best_score = score
    return best


def measure_particle(gray: np.ndarray, x1: float, y1: float, x2: float, y2: float, xc: float, yc: float):
    h, w = gray.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad = int(math.ceil(max(2.0, max(bw, bh) * 0.30)))

    rx1 = max(0, int(math.floor(x1)) - pad)
    ry1 = max(0, int(math.floor(y1)) - pad)
    rx2 = min(w, int(math.ceil(x2)) + pad + 1)
    ry2 = min(h, int(math.ceil(y2)) + pad + 1)

    roi = gray[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        diameter_px = max(bw, bh)
        return diameter_px, xc, yc, rx1, ry1, rx2, ry2, "bbox_fallback", np.nan, 0

    if roi.dtype != np.uint8:
        roi_u8 = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        roi_u8 = roi

    blur = cv2.GaussianBlur(roi_u8, (3, 3), 0)
    otsu_threshold, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    local_cx = xc - rx1
    local_cy = yc - ry1
    selected = component_for_particle(binary, local_cx, local_cy)

    method = "otsu_component"
    if selected is None:
        p20 = np.percentile(blur, 20)
        binary = (blur <= p20).astype(np.uint8) * 255
        selected = component_for_particle(binary, local_cx, local_cy)
        method = "percentile20_component"

    if selected is None:
        diameter_px = max(bw, bh)
        return diameter_px, xc, yc, rx1, ry1, rx2, ry2, "bbox_fallback", float(otsu_threshold), 0

    _label, stats, centroid = selected
    area = float(stats[cv2.CC_STAT_AREA])
    diameter_px = 2.0 * math.sqrt(area / math.pi)
    seg_x = rx1 + float(centroid[0])
    seg_y = ry1 + float(centroid[1])
    return diameter_px, seg_x, seg_y, rx1, ry1, rx2, ry2, method, float(otsu_threshold), int(area)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-dir",
        default="./260106/05_03_xyproj/C000H001S0011",
        help="Directory containing the xy projection image sequence.",
    )
    parser.add_argument("--out-root", default="runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        default=True,
        help="Remove the run output directory before writing. This is the default.",
    )
    parser.add_argument("--append", dest="overwrite", action="store_false", help="Append to an existing run directory.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N frames.")
    parser.add_argument("--no-vis", action="store_true", help="Skip visualization PNG output.")
    parser.add_argument("--no-per-track-csv", action="store_true", help="Skip per-track CSV files.")
    parser.add_argument("--profile", action="store_true", help="Print coarse timing breakdown.")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--iou", type=float, default=0.15)
    parser.add_argument("--weights", default="src/best.pt", help="YOLO weights path.")
    parser.add_argument("--tracker", default="custombotsort.yaml")
    parser.add_argument("--device", default=None, help="Torch device: 0, 1, ... or cpu. Default is first CUDA device.")
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--half", action="store_true", help="Use FP16 inference on CUDA.")
    parser.add_argument(
        "--pixel-pitch-um",
        type=float,
        default=10.0,
        help="Micrometers per pixel used for diameter_um.",
    )
    parser.add_argument(
        "--no-measure-diameter",
        action="store_true",
        help="Skip Otsu component equivalent-diameter measurement.",
    )
    args = parser.parse_args()

    weights = args.weights

    image_dir = args.image_dir
    # image_dir = "subimgs"
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")

    imgsz = args.imgsz
    conf = args.conf
    iou = args.iou
    if torch.cuda.is_available():
        if args.device is None:
            device = 0
        elif args.device.lower() == "cpu":
            device = "cpu"
        else:
            device = int(args.device)
            if device >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {device} was requested, but only {torch.cuda.device_count()} device(s) are visible")
    else:
        if args.device not in (None, "cpu"):
            print("WARNING: CUDA is not available. Falling back to CPU.")
        device = "cpu"
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    tracker_yaml = args.tracker

    out_root = args.out_root
    # run_name = "subimgs_yolo26"
    run_name = args.run_name or os.path.basename(os.path.normpath(image_dir))

    save_vis = not args.no_vis
    save_per_track_csv = not args.no_per_track_csv
    measure_diameter = not args.no_measure_diameter
    vis_thickness = 5
    vis_font_scale = 0.4

    # コントラスト補正
    contrast_in_max = 75
    apply_contrast_for_inference = True   # ←推論にも反映したいなら True（注意：学習時と分布が変わる）
    apply_contrast_for_vis = True         # ←可視化のみ反映したいなら True

    # =============================
    out_dir = os.path.join(out_root, run_name)
    if args.overwrite and os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    out_dir = ensure_dir(out_dir)
    vis_dir = ensure_dir(os.path.join(out_dir, "vis")) if save_vis else None
    csv_dir = ensure_dir(os.path.join(out_dir, "tracks_csv"))

    # 画像列を収集して自然順ソート
    img_paths = []
    for ext in exts:
        img_paths.extend(glob.glob(os.path.join(image_dir, ext)))
    img_paths = sorted(img_paths, key=natural_key)
    if args.limit is not None:
        img_paths = img_paths[:args.limit]

    if not img_paths:
        raise FileNotFoundError(f"No images found in: {image_dir}")

    print(f"torch: {torch.__version__}, cuda: {torch.cuda.is_available()}, device: {device}")
    if torch.cuda.is_available() and device != "cpu":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("WARNING: CUDA is not available. Inference will run on CPU.")

    model = YOLO(weights)

    # CSV を「全検出まとめ」と「IDごと」にストリーミングで書く（メモリ節約）
    # フィールドは固定（ここに入れたものが「持ってるbbox情報」）
    fieldnames = [
        "frame", "file",
        "track_id", "class_id", "conf",
        "x1", "y1", "x2", "y2",
        "xc", "yc", "w", "h",
        "x1n", "y1n", "x2n", "y2n",
        "xcn", "ycn", "wn", "hn",
        "img_w", "img_h",
    ]
    diameter_fieldnames = [
        "row_id",
        "diameter_px",
        "diameter_um",
        "seg_xc",
        "seg_yc",
        "roi_x1",
        "roi_y1",
        "roi_x2",
        "roi_y2",
        "diameter_method",
        "otsu_threshold",
        "seg_area_px",
    ]
    if measure_diameter:
        fieldnames.extend(diameter_fieldnames)

    all_csv_path = os.path.join(out_dir, "tracks_all.csv")
    all_f, all_w = open_append_writer(all_csv_path, fieldnames)
    diameter_csv_path = os.path.join(out_dir, "tracks_with_diameter.csv") if measure_diameter else None
    diameter_f = None
    diameter_w = None
    if measure_diameter:
        diameter_f, diameter_w = open_append_writer(diameter_csv_path, fieldnames)

    per_track_files = {}   # tid -> file handle
    per_track_writers = {} # tid -> DictWriter

    # サマリ用（オンライン集計）
    stats = defaultdict(lambda: {"len": 0, "frame_first": None, "frame_last": None})
    timing = defaultdict(float)
    row_id = 0

    try:
        for frame_idx, img_path in enumerate(tqdm(img_paths, desc="Tracking", unit="frame")):
            t0 = time.perf_counter()
            img = cv2.imread(img_path)
            timing["read"] += time.perf_counter() - t0
            if img is None:
                continue

            t0 = time.perf_counter()
            gray_for_measure = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if measure_diameter else None
            timing["measure"] += time.perf_counter() - t0

            img_for_infer = img
            img_for_vis = img

            t0 = time.perf_counter()
            if apply_contrast_for_inference:
                img_for_infer = apply_contrast(img_for_infer, in_max=contrast_in_max)

            if apply_contrast_for_vis and (not apply_contrast_for_inference):
                # 推論に反映しないが、可視化は上げたい場合
                img_for_vis = apply_contrast(img_for_vis, in_max=contrast_in_max)
            else:
                # 推論に反映しているなら、その結果を可視化の土台にする方が見た目が一致する
                img_for_vis = img_for_infer
            timing["preprocess"] += time.perf_counter() - t0

            # 重要：persist=True で tracker 状態を維持
            t0 = time.perf_counter()
            results = model.track(
                source=img_for_infer,  # numpy配列を直接渡す
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                tracker=tracker_yaml,
                persist=True,
                verbose=False,
                save=False,
                device=device,
                max_det=args.max_det,
                half=args.half,
            )
            timing["track"] += time.perf_counter() - t0
            r = results[0]
            boxes = r.boxes

            # 可視化（bbox + ID のみ）
            if save_vis:
                t0 = time.perf_counter()
                vis_img = img_for_vis.copy()
                if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    track_ids = boxes.id.cpu().numpy().astype(int)
                    vis_img = draw_boxes_with_id_only(
                        vis_img, xyxy, track_ids,
                        thickness=vis_thickness,
                        font_scale=vis_font_scale,
                        font_thickness=1,
                    )
                out_path = os.path.join(vis_dir, os.path.basename(img_path))
                cv2.imwrite(out_path, vis_img)
                timing["visualize"] += time.perf_counter() - t0

            # bbox情報の保存
            if boxes is None or len(boxes) == 0 or boxes.id is None:
                continue

            t0 = time.perf_counter()
            track_ids = boxes.id.cpu().numpy().astype(int)
            cls_ids = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.full(len(track_ids), -1)
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.full(len(track_ids), np.nan)
            xyxy = boxes.xyxy.cpu().numpy()
            xywh = boxes.xywh.cpu().numpy()

            h, w = r.orig_shape

            for i in range(len(track_ids)):
                tid = int(track_ids[i])
                x1, y1, x2, y2 = xyxy[i].tolist()
                xc, yc, bw, bh = xywh[i].tolist()

                row = {
                    "frame": frame_idx,
                    "file": os.path.basename(img_path),
                    "track_id": tid,
                    "class_id": int(cls_ids[i]),
                    "conf": float(confs[i]),

                    "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                    "xc": float(xc), "yc": float(yc), "w": float(bw), "h": float(bh),

                    "x1n": float(x1 / w), "y1n": float(y1 / h), "x2n": float(x2 / w), "y2n": float(y2 / h),
                    "xcn": float(xc / w), "ycn": float(yc / h), "wn": float(bw / w), "hn": float(bh / h),

                    "img_w": int(w),
                    "img_h": int(h),
                }

                if measure_diameter:
                    t_measure = time.perf_counter()
                    diameter_px, seg_x, seg_y, rx1, ry1, rx2, ry2, method, otsu_threshold, area = measure_particle(
                        gray_for_measure, x1, y1, x2, y2, xc, yc
                    )
                    timing["measure"] += time.perf_counter() - t_measure
                    row.update({
                        "row_id": row_id,
                        "diameter_px": f"{diameter_px:.6f}",
                        "diameter_um": f"{diameter_px * args.pixel_pitch_um:.6f}",
                        "seg_xc": f"{seg_x:.6f}",
                        "seg_yc": f"{seg_y:.6f}",
                        "roi_x1": rx1,
                        "roi_y1": ry1,
                        "roi_x2": rx2,
                        "roi_y2": ry2,
                        "diameter_method": method,
                        "otsu_threshold": f"{otsu_threshold:.6f}" if np.isfinite(otsu_threshold) else "",
                        "seg_area_px": area,
                    })
                    row_id += 1

                # 全体CSVへ
                all_w.writerow(row)
                if diameter_w is not None:
                    diameter_w.writerow(row)

                # IDごとのCSVへ（ファイルは必要に応じて開く）
                if save_per_track_csv:
                    if tid not in per_track_writers:
                        track_csv_path = os.path.join(csv_dir, f"track_{tid:06d}.csv")
                        f, wri = open_append_writer(track_csv_path, fieldnames)
                        per_track_files[tid] = f
                        per_track_writers[tid] = wri

                    per_track_writers[tid].writerow(row)

                # サマリ更新
                st = stats[tid]
                st["len"] += 1
                if st["frame_first"] is None:
                    st["frame_first"] = frame_idx
                st["frame_last"] = frame_idx
            timing["csv"] += time.perf_counter() - t0

    finally:
        # ファイルクローズ
        all_f.close()
        if diameter_f is not None:
            diameter_f.close()
        for f in per_track_files.values():
            f.close()

    # サマリCSVを書き出し
    summary_path = os.path.join(out_dir, "tracks_summary.csv")
    summary_fieldnames = ["track_id", "len", "frame_first", "frame_last"]
    summary_rows = []
    for tid, st in stats.items():
        summary_rows.append({
            "track_id": tid,
            "len": st["len"],
            "frame_first": st["frame_first"],
            "frame_last": st["frame_last"],
        })
    summary_rows.sort(key=lambda r: (-r["len"], r["track_id"]))

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=summary_fieldnames)
        wri.writeheader()
        wri.writerows(summary_rows)

    print(f"Done. Output dir: {out_dir}")
    if save_vis:
        print(f"- vis: {vis_dir}")
    print(f"- all: {all_csv_path}")
    if diameter_csv_path is not None:
        print(f"- with diameter: {diameter_csv_path}")
    if save_per_track_csv:
        print(f"- per-track: {csv_dir}")
    print(f"- summary: {summary_path}")
    if args.profile:
        total = sum(timing.values())
        print("Timing:")
        for name in ["read", "preprocess", "track", "visualize", "measure", "csv"]:
            sec = timing[name]
            pct = (sec / total * 100.0) if total else 0.0
            print(f"- {name}: {sec:.3f}s ({pct:.1f}%)")
        if img_paths and total:
            print(f"- throughput: {len(img_paths) / total:.2f} fps")


if __name__ == "__main__":
    main()

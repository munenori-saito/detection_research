# 逆走車検知 — ベースライン v2 (2026-12-03)
# 構成: YOLO (ultralytics) で車両検出 → ByteTrack で追跡 → 進行方向ベクトルと
#       車線の正方向を比べて、数フレーム連続で逆なら逆走候補としてフラグする。
# 旧 starter (旧starter（簡易セントロイド追跡版）) の簡易セントロイド追跡を、
# ultralytics 標準の ByteTrack (model.track) に置き換えた版。
#
# 使い方:
#   pip install ultralytics opencv-python numpy
#   python3 detect_reverse.py --video normal1.mp4 --direction 1,0 --out out_normal1
#   逆走(疑似)動画は元動画を逆再生して作る:
#     ffmpeg -i normal1.mp4 -vf reverse -an wrongway1.mp4
#   python3 detect_reverse.py --video wrongway1.mp4 --direction 1,0 --out out_wrong1
#
# --direction は画面上の「その車線の正方向」ベクトル (dx,dy):
#   左→右 1,0 / 右→左 -1,0 / 上→下 0,1 / 下→上 0,-1
# 注意: 対向車線が両方写る動画では、正方向は車線ごとに違う。
#       最初の試行では「全車線が同じ向きに走る」動画か、片側だけの画角を使うこと。
#
# 出力: <out>/annotated.mp4 (逆走候補は赤枠+ID), <out>/events.csv (ID・時刻・連続フレーム数)
# 先生への提出物ではなく、手元で方向判定の土台を試すための試行用。

import argparse
import csv
import math
import os
import sys

import cv2
import numpy as np

VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
HISTORY_LEN = 15       # 進行方向ベクトルを作るのに使う過去フレーム数
CONSEC_FRAMES = 5      # 逆と判定が何フレーム連続したらフラグするか
MIN_MOVE_PX = 3.0      # これ未満の移動は「止まっている/揺れ」として方向判定しない


def main():
    ap = argparse.ArgumentParser(description="逆走車検知ベースライン v2 (YOLO + ByteTrack + 方向判定)")
    ap.add_argument("--video", required=True, help="入力動画ファイル")
    ap.add_argument("--direction", default="1,0", help="正方向ベクトル dx,dy (例: 1,0=左→右)")
    ap.add_argument("--model", default="yolov8n.pt", help="YOLOモデル (既定 yolov8n.pt)")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml / botsort.yaml")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--out", default="out")
    ap.add_argument("--consec", type=int, default=CONSEC_FRAMES)
    args = ap.parse_args()

    try:
        dx, dy = (float(v) for v in args.direction.split(","))
    except ValueError:
        sys.exit("--direction は dx,dy の形で指定してください (例: -1,0)")
    norm = math.hypot(dx, dy)
    if norm == 0:
        sys.exit("--direction はゼロベクトルにできません")
    correct = np.array([dx / norm, dy / norm])

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics がありません: pip install ultralytics opencv-python numpy")
    if not os.path.isfile(args.video):
        sys.exit(f"動画が見つかりません: {args.video}")

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = cv2.VideoWriter(
        os.path.join(args.out, "annotated.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    csv_path = os.path.join(args.out, "events.csv")

    history = {}       # track_id -> [(cx, cy), ...]
    wrong_streak = {}  # track_id -> 逆判定の連続フレーム数
    flagged = set()
    frame_idx = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["vehicle_id", "time_s", "frame", "wrong_streak_frames"])
        # stream=True で1フレームずつ処理する (長い動画でもメモリを食わない)
        results = model.track(source=args.video, tracker=args.tracker,
                              conf=args.conf, verbose=False, stream=True)
        for result in results:
            frame_idx += 1
            frame = result.orig_img.copy()
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for box, tid in zip(boxes, boxes.id):
                    if int(box.cls[0]) not in VEHICLE_CLASSES:
                        continue
                    tid = int(tid)
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    pts = history.setdefault(tid, [])
                    pts.append((cx, cy))
                    if len(pts) > HISTORY_LEN:
                        pts.pop(0)
                    if len(pts) >= 2:
                        vx, vy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
                        speed = math.hypot(vx, vy)
                        if speed > MIN_MOVE_PX:
                            dot = (vx * correct[0] + vy * correct[1]) / speed
                            wrong_streak[tid] = wrong_streak.get(tid, 0) + 1 if dot < 0 else 0
                        else:
                            wrong_streak[tid] = 0
                    if wrong_streak.get(tid, 0) >= args.consec and tid not in flagged:
                        flagged.add(tid)
                        writer_csv.writerow([tid, round(frame_idx / fps, 2), frame_idx,
                                             wrong_streak[tid]])
                        print(f"逆走候補: ID {tid} 時刻 {frame_idx / fps:.2f}s "
                              f"フレーム {frame_idx} 連続 {wrong_streak[tid]}")
                    is_wrong = tid in flagged
                    color = (0, 0, 255) if is_wrong else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"ID {tid}" + (" WRONG-WAY" if is_wrong else ""),
                                (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, color, 2)
            cv2.putText(frame, f"frame {frame_idx}  correct dir=({correct[0]:.1f},{correct[1]:.1f})",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            writer.write(frame)

    writer.release()
    print(f"完了: {frame_idx} フレーム処理, 逆走候補 {len(flagged)} 件 "
          f"(ID: {sorted(flagged) if flagged else 'なし'})")
    print(f"出力: {os.path.join(args.out, 'annotated.mp4')}, {csv_path}")


if __name__ == "__main__":
    main()

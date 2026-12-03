import argparse
import csv
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_GATE = "0.58,0.38;1.00,0.05;1.00,1.00;0.72,1.00;0.61,0.66"
DEFAULT_IGNORE = ["0.38,0.27,0.47,0.43"]                  


def parse_polygon(s, W, H):
    pts = [tuple(map(float, p.split(","))) for p in s.split(";")]
    return np.array([[x * W, y * H] for x, y in pts], np.float32)


def in_poly(poly, pt):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


class GateCounter:
    """Рахує унікальних людей, чий центр рамки перебував у зоні воріт
    щонайменше min_frames кадрів (враховує і тих, хто вже був у зоні на початку)."""

    def __init__(self, poly, min_frames=4):
        self.poly = poly
        self.min_frames = min_frames
        self.inside_frames = defaultdict(int)
        self.counted = set()

    def update(self, tid, point):
        if not in_poly(self.poly, point):
            return False
        self.inside_frames[tid] += 1
        if tid not in self.counted and self.inside_frames[tid] >= self.min_frames:
            self.counted.add(tid)
            return True
        return False

    @property
    def count(self):
        return len(self.counted)


class StaticFilter:
    """Відкидає об'єкти, що не рухаються (портрет, плакат)."""

    def __init__(self, frame_w, min_age=10, min_move=0.012):
        self.min_age = min_age
        self.thr = min_move * frame_w
        self.hist = defaultdict(lambda: deque(maxlen=30))
        self.valid = set()

    def check(self, tid, box):
        if tid in self.valid:
            return True
        h = self.hist[tid]
        h.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        if len(h) < self.min_age:
            return False
        a = np.array(h)
        if max(np.ptp(a[:, 0]), np.ptp(a[:, 1])) >= self.thr:
            self.valid.add(tid)
            del self.hist[tid]
            return True
        return False

    @property
    def rejected_count(self):
        return sum(1 for t, h in self.hist.items() if len(h) >= self.min_age)


def draw_overlay(frame, gate, boxes, ids, frame_idx, fps, draw_gate=False):
    if draw_gate:                      
        ov = frame.copy()
        cv2.fillPoly(ov, [gate.poly.astype(np.int32)], (255, 120, 0))
        cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)
        cv2.polylines(frame, [gate.poly.astype(np.int32)], True, (255, 120, 0), 3)

    for box, tid in zip(boxes, ids):
        x1, y1, x2, y2 = map(int, box)
        col = (0, 0, 255) if tid in gate.counted else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, f"ID {tid}", (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    panel = [f"Through gate: {gate.count}", f"In frame: {len(ids)}"]
    cv2.rectangle(frame, (10, 10), (360, 20 + 32 * len(panel)), (0, 0, 0), -1)
    for i, t in enumerate(panel):
        cv2.putText(frame, t, (20, 38 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"t={frame_idx / fps:6.1f}s", (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def pick_gate(source, frame_no):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Не вдалося прочитати кадр")
    H, W = frame.shape[:2]
    s = min(1.0, 1400 / W)
    img = cv2.resize(frame, (int(W * s), int(H * s)))
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))

    cv2.namedWindow("pick")
    cv2.setMouseCallback("pick", cb)
    print("ЛКМ - додати точку, Backspace - видалити, Enter - готово, Esc - вихід")
    while True:
        v = img.copy()
        for p in pts:
            cv2.circle(v, p, 5, (0, 0, 255), -1)
        if len(pts) > 1:
            cv2.polylines(v, [np.array(pts)], True, (0, 255, 255), 2)
        cv2.imshow("pick", v)
        k = cv2.waitKey(30) & 0xFF
        if k == 13:
            break
        if k == 27:
            return
        if k == 8 and pts:
            pts.pop()
    cv2.destroyAllWindows()
    fr = [(x / img.shape[1], y / img.shape[0]) for x, y in pts]
    print('\n--gate "' + ";".join(f"{x:.3f},{y:.3f}" for x, y in fr) + '"')


def parse_args():
    p = argparse.ArgumentParser(description="Підрахунок людей крізь ворота (YOLOv8 + ByteTrack)")
    p.add_argument("--source", default="16755240_2560_1440_30fps.mp4")
    p.add_argument("--model", default="yolov8m.pt")
    p.add_argument("--gate", default=DEFAULT_GATE,
                   help='багатокутник воріт "x,y;x,y;..." (частки кадру)')
    p.add_argument("--ignore", action="append", default=None,
                   help="зона ігнорування x1,y1,x2,y2 (можна кілька разів)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="output/result.mp4")
    p.add_argument("--csv", default="output/events.csv")
    p.add_argument("--max-width", type=int, default=1920)
    p.add_argument("--min-age", type=int, default=10,
                   help="скільки кадрів спостерігати трек перед рішенням 'рухається / ні'")
    p.add_argument("--min-move", type=float, default=0.012,
                   help="мін. зміщення треку у частках ШИРИНИ кадру")
    p.add_argument("--pick-gate", action="store_true", help="вибрати зону воріт мишею і вийти")
    p.add_argument("--pick-frame", type=int, default=150)
    p.add_argument("--draw-gate", action="store_true", help="малювати зону воріт на відео (за замовч. вимкнено)")
    p.add_argument("--show", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.pick_gate:
        pick_gate(args.source, args.pick_frame)
        return

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Не вдалося відкрити відео: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = min(1.0, args.max_width / W0)
    W, H = int(W0 * scale), int(H0 * scale)

    gate = GateCounter(parse_polygon(args.gate, W, H))
    ignore_rects = [tuple(map(float, r.split(","))) for r in (args.ignore or DEFAULT_IGNORE)]
    ignore_rects = [(a * W, b * H, c * W, d * H) for a, b, c, d in ignore_rects]
    static = StaticFilter(W, args.min_age, args.min_move)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    model = YOLO(args.model)

    seen_ids, log = set(), []
    frame_idx, t0 = 0, time.time()
    print(f"Відео: {W0}x{H0} @ {fps:.1f} fps, кадрів: {total}. Обробка {W}x{H}...")

    def in_ignore(box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        small = (box[3] - box[1]) < 0.2 * H       
        return small and any(a <= cx <= c and b <= cy <= d for a, b, c, d in ignore_rects)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)

        res = model.track(frame, persist=True, classes=[0], conf=args.conf,
                          imgsz=args.imgsz, tracker=args.tracker,
                          device=args.device, verbose=False)[0]

        boxes, ids = [], []
        if res.boxes is not None and res.boxes.id is not None:
            for box, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().tolist()):
                if in_ignore(box) or not static.check(tid, box):
                    continue
                boxes.append(box)
                ids.append(tid)

        for box, tid in zip(boxes, ids):
            seen_ids.add(tid)
            center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            if gate.update(tid, center):
                log.append([frame_idx, round(frame_idx / fps, 2), tid, "GATE"])
                print(f"[{frame_idx / fps:7.2f}s] ID {tid}: через ворота (gate={gate.count})")

        draw_overlay(frame, gate, boxes, ids, frame_idx, fps, args.draw_gate)
        writer.write(frame)
        if args.show:
            cv2.imshow("People counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  кадр {frame_idx}/{total}  ({frame_idx / (time.time() - t0):.1f} fps)")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "track_id", "event"])
        w.writerows(log)

    print("\n=== РЕЗУЛЬТАТ ===")
    print(f"Пройшли крізь ворота (під синьою вивіскою): {gate.count}")
    print(f"Унікальних людей (ID): {len(seen_ids)}")
    print(f"Відхилено як нерухомі (портрети тощо): {static.rejected_count}")
    print(f"Відео: {args.out}\nЖурнал: {args.csv}")


if __name__ == "__main__":
    main()
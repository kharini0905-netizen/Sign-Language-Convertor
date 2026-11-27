"""Record training samples from your webcam.

Keys
  a-z     choose the letter you are about to record
  1       choose the label 'space'   (a gesture you pick, e.g. open palm)
  2       choose the label 'del'     (a gesture you pick, e.g. fist)
  SPACE   start / stop recording the chosen label
  ESC     quit
"""
import argparse
import csv
import os
from collections import Counter

import cv2

from common import HandTracker, extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=1, help="1 for one-handed signs, 2 for two-handed (e.g. ISL)")
    ap.add_argument("--samples", type=int, default=300, help="target samples per label")
    ap.add_argument("--out", default="data/landmarks.csv")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts = Counter()
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            for row in csv.reader(f):
                if row:
                    counts[row[0]] += 1

    cap = cv2.VideoCapture(args.camera)
    tracker = HandTracker(max_hands=args.hands)
    f = open(args.out, "a", newline="")
    writer = csv.writer(f)
    label, recording = None, False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)
        tracker.draw(frame, hands)
        feats = extract_features(hands, args.hands)

        if recording and label and feats is not None:
            writer.writerow([label, *feats.tolist()])
            counts[label] += 1
            if counts[label] >= args.samples:
                recording = False

        status = "REC" if recording else "idle"
        cv2.putText(frame, f"label: {label}  [{status}]  count: {counts[label] if label else 0}/{args.samples}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if recording else (0, 200, 255), 2)
        cv2.putText(frame, "a-z/1/2 = label | SPACE = record | ESC = quit",
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("Collect data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == 32:
            recording = (not recording) if label else False
        elif key == ord("1"):
            label, recording = "space", False
        elif key == ord("2"):
            label, recording = "del", False
        elif 65 <= key <= 90 or 97 <= key <= 122:
            label, recording = chr(key).upper(), False

    f.close()
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Samples per label:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()

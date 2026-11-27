"""Real-time sign -> letters -> words.

Hold a sign steady to type its letter. Show your 'space' gesture to end a word
(and speak it), your 'del' gesture to delete. To type the same letter twice,
drop your hand (or change sign) in between.

Keys: c = clear, s = speak the text, q / ESC = quit
"""
import argparse
import threading
from collections import Counter, deque

import cv2
import joblib

from common import HandTracker, extract_features

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


def speak(text):
    if not pyttsx3 or not text.strip():
        return

    def _run():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()

    threading.Thread(target=_run, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.pkl")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.7, help="min prediction confidence")
    ap.add_argument("--smooth", type=int, default=7, help="frames used for majority vote")
    ap.add_argument("--hold", type=int, default=15, help="stable frames needed to commit a letter")
    ap.add_argument("--no-speak", action="store_true")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    clf, n_hands = bundle["model"], bundle["hands"]

    cap = cv2.VideoCapture(args.camera)
    tracker = HandTracker(max_hands=n_hands)
    window = deque(maxlen=args.smooth)
    text, last_cand, hold = "", None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)
        tracker.draw(frame, hands)
        feats = extract_features(hands, n_hands)

        cand, conf = None, 0.0
        if feats is None:
            window.clear()
        else:
            proba = clf.predict_proba([feats])[0]
            i = int(proba.argmax())
            conf = float(proba[i])
            window.append(clf.classes_[i] if conf >= args.conf else None)
            if len(window) == window.maxlen:
                top, n = Counter(window).most_common(1)[0]
                if top is not None and n >= int(0.7 * window.maxlen):
                    cand = top

        if cand is not None and cand == last_cand:
            hold += 1
        else:
            hold = 1 if cand is not None else 0
        last_cand = cand

        if cand is not None and hold == args.hold:  # commit once per sustained sign
            if cand == "space":
                if not args.no_speak:
                    speak(text.split(" ")[-1] if text and not text.endswith(" ") else "")
                text += " "
            elif cand == "del":
                text = text[:-1]
            else:
                text += cand

        # --- HUD ---
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 90), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, f"Sign: {cand or '-'}  ({conf:.2f})", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        bar = int(min(hold / args.hold, 1.0) * 200)
        cv2.rectangle(frame, (10, 38), (210, 50), (80, 80, 80), 1)
        cv2.rectangle(frame, (10, 38), (10 + bar, 50), (0, 255, 0), -1)
        cv2.putText(frame, text[-38:] + "_", (10, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(frame, "c=clear  s=speak  q=quit", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.imshow("Sign to text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("c"):
            text = ""
        elif key == ord("s"):
            speak(text)

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Final text:", text)


if __name__ == "__main__":
    main()

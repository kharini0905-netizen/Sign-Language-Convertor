"""Shared helpers: MediaPipe hand tracking + landmark feature extraction."""
import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.6, tracking_conf=0.5):
        self.max_hands = max_hands
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        return result.multi_hand_landmarks or []

    @staticmethod
    def draw(frame, hands):
        for h in hands:
            mp_draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)

    def close(self):
        self.hands.close()


def _normalize(hand):
    """21 landmarks -> 63 numbers, relative to the wrist and scaled by hand size.
    This makes the features independent of where the hand is and how far it is."""
    pts = np.array([[l.x, l.y, l.z] for l in hand.landmark], dtype=np.float32)
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale < 1e-6:
        scale = 1.0
    return (pts / scale).flatten()


def extract_features(hands, max_hands=1):
    """Returns a vector of 63 * max_hands floats, or None if no hand is visible.
    Hands are ordered left-to-right on screen; missing hands are zero-padded."""
    if not hands:
        return None
    hands = sorted(hands, key=lambda h: h.landmark[0].x)[:max_hands]
    feats = [_normalize(h) for h in hands]
    while len(feats) < max_hands:
        feats.append(np.zeros(63, dtype=np.float32))
    return np.concatenate(feats)

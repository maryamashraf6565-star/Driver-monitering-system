"""
object_detector.py
------------------
Everything about the driver's actions, using YOUR fine-tuned YOLO26n
(models/dms_best_5class.pt: Drinking, Eating, Phone, Smoking, Seatbelt):
  - behaviors: Drinking, Eating, Using Phone, Smoking  (one main behavior per frame + timer)
  - seatbelt:  checked separately -> "No seatbelt" warning if no belt is seen for a while.
    The belt is thin and often has the colour of the clothes, so it gets its own look twice a
    second: zoomed in on the chest, with more contrast and a lower confidence limit. To keep false
    alarms out, the belt counts as On only if it is found in 2 looks within 4 seconds.

It receives a frame from main.py, draws boxes on it, and RETURNS a result dict.
That dict is what later files (state_classifier.py, logger.py) will use.

This file knows NOTHING about the camera, the eyes, or the window.
"""

import os
import time
from collections import deque

import cv2 as cv
from ultralytics import YOLO

from background import Background


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Where the model may be (first one found is used): project/models/ (next to app/) or app/models/
CANDIDATE_MODEL_PATHS = [
    os.path.join(SCRIPT_DIR, "..", "models", "dms_best_5class.pt"),
    os.path.join(SCRIPT_DIR, "models", "dms_best_5class.pt"),
    os.path.join(SCRIPT_DIR, "..", "models", "best.pt"),
    os.path.join(SCRIPT_DIR, "models", "best.pt"),
]


def to_behavior(class_name):
    """
    Turns the model's class name into one of the project's behavior names.
    Works by keywords, so small differences in spelling do not matter.
      'talking on phone', 'texting'  -> 'Using Phone'
      'eating'                       -> 'Eating'
      'drinking'                     -> 'Drinking'
      'smoking', 'cigarette'         -> 'Smoking'
      'seatbelt'                     -> 'Seatbelt'   (handled separately, not a behavior)
      anything else                  -> the name in Title Case
    """
    name = class_name.lower().replace("_", " ").replace("-", " ")
    if "seat" in name or "belt" in name:
        return "Seatbelt"
    if "smok" in name or "cigar" in name:
        return "Smoking"
    if "phone" in name or "text" in name:
        return "Using Phone"
    if "eat" in name:
        return "Eating"
    if "drink" in name:
        return "Drinking"
    return name.title()


class ObjectDetector:
    """Runs YOLO on frames and keeps track of how long a behavior lasts."""

    def __init__(self, model_path=None, conf=0.5, imgsz=640, every_n=2, warn_after=1.0,
                 check_seatbelt=True, seatbelt_warn_after=5.0,
                 belt_conf=0.3, belt_every=0.5, belt_window=4.0, belt_hits=2):
        model_path = model_path or self._find_model()
        self.model = YOLO(model_path)
        self.class_names = self.model.names          # e.g. {0: 'drinking', 1: 'eating', ...}
        print(f"[ObjectDetector] Loaded {model_path}")
        print(f"[ObjectDetector] Classes: {self.class_names}")

        self.conf       = conf         # ignore detections below this confidence
        self.imgsz      = imgsz        # use the SAME size you trained with (640 on Kaggle)
        self.every_n    = max(1, every_n)   # run YOLO every N frames (higher FPS)
        self.warn_after = warn_after   # seconds a behavior must last before the warning

        self._frame_i         = 0
        self._last_detections = []     # reused until YOLO (in the background) has a new result
        self._worker = Background(self._look)
        self._face_box = None

        # ---- behavior timer (same idea as the eye-closed timer) ---------------
        self.current_behavior = None
        self.behavior_start   = None
        # -----------------------------------------------------------------------

        # ---- seatbelt check ----------------------------------------------------
        # set check_seatbelt=False when testing at a desk (no seatbelt there)
        self.check_seatbelt      = check_seatbelt
        self.seatbelt_warn_after = seatbelt_warn_after   # seconds without a belt before warning
        self.last_seatbelt_seen  = time.time()            # grace period at start
        self.belt_conf   = belt_conf       # limit for the zoomed chest look (lower than conf)
        self.belt_every  = belt_every      # seconds between two belt looks
        self.belt_window = belt_window     # the belt is On if it was found in at least belt_hits
        self.belt_hits   = belt_hits       #   looks of the last belt_window seconds
        self._belt_ids   = [k for k, v in self.class_names.items() if to_behavior(v) == "Seatbelt"]
        self._belt_looks = deque()         # (time, confidence) of the last looks
        self._belt_det   = None            # newest belt box (in full-image pixels)
        self._last_belt_look = 0.0
        self._clahe = cv.createCLAHE(3.0, (8, 8))          # local contrast
        # -----------------------------------------------------------------------

    @staticmethod
    def _find_model():
        for p in CANDIDATE_MODEL_PATHS:
            if os.path.exists(p):
                return os.path.normpath(p)
        raise FileNotFoundError(
            "Model not found. Put dms_best_5class.pt in one of these places:\n  "
            + "\n  ".join(os.path.normpath(p) for p in CANDIDATE_MODEL_PATHS)
        )

    # ------------------------------------------------------------------------
    def _detect(self, frame):
        """Runs YOLO once. Returns a list of detections (dicts)."""
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        boxes = results[0].boxes

        detections = []
        for xyxy, c, k in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            class_name = self.class_names[int(k)]
            detections.append({
                "class_name": class_name,             # name from your dataset
                "behavior":   to_behavior(class_name),  # name used by the project
                "confidence": float(c),
                "box":        [int(v) for v in xyxy],    # x1, y1, x2, y2 in pixels
            })
        return detections

    def _look(self, frame, face_box):
        """The background job: the normal detection + (twice a second) the zoomed belt look.
        Returns (detections, belt) with belt = None (not looked), or (confidence, detection or None)."""
        detections = self._detect(frame)
        belt = None
        if face_box is not None and self._belt_ids:
            belt = self._find_belt(frame, face_box)
            full = [d for d in detections if d["behavior"] == "Seatbelt"]      # the normal look counts too
            if full and full[0]["confidence"] > belt[0]:
                belt = (full[0]["confidence"], full[0])
        return [d for d in detections if d["behavior"] != "Seatbelt"], belt

    def _find_belt(self, frame, face_box):
        x1, y1, x2, y2 = face_box
        h, w = frame.shape[:2]
        fw, cx = x2 - x1, (x1 + x2) / 2
        left, right = int(max(0, cx - 2 * fw)), int(min(w, cx + 2 * fw))
        top = int(max(0, (y1 + y2) / 2))                    # from the middle of the face down
        chest = frame[top:, left:right]
        if chest.shape[0] < 60 or chest.shape[1] < 60:
            return 0.0, None
        lab = cv.cvtColor(chest, cv.COLOR_BGR2LAB)
        lab[..., 0] = self._clahe.apply(lab[..., 0])
        r = self.model(cv.cvtColor(lab, cv.COLOR_LAB2BGR), conf=0.05, imgsz=self.imgsz,
                       classes=self._belt_ids, verbose=False)[0].boxes
        if len(r) == 0:
            return 0.0, None
        i = int(r.conf.argmax())
        c, (a, b, d, e) = float(r.conf[i]), r.xyxy[i].tolist()
        return c, {"class_name": "Seatbelt", "behavior": "Seatbelt", "confidence": c,
                   "box": [int(a) + left, int(b) + top, int(d) + left, int(e) + top]}

    def _draw(self, frame, detections):
        for d in detections:
            x1, y1, x2, y2 = d["box"]
            color = (0, 200, 0) if d["behavior"] == "Seatbelt" else (0, 165, 255)   # belt green, rest orange
            cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv.putText(frame, f'{d["behavior"]} {d["confidence"]:.2f}', (x1, max(y1 - 8, 15)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ------------------------------------------------------------------------
    def process(self, frame, clean_frame=None, face_points=None):
        """
        Detects behaviors in one frame. Draws on `frame` and returns a result dict.
        clean_frame: the camera image BEFORE anything was drawn on it (head-pose axes,
                     boxes...). YOLO looks at this one, so drawings are not mistaken for objects.
        face_points: eye_result["landmarks"] from drowsiness.py, tells where the chest is.
        """
        # 1) YOLO runs in the background (at most every N frames); reuse the last result in between
        now = time.time()
        if face_points:
            xs, ys = [p[0] for p in face_points], [p[1] for p in face_points]
            self._face_box = (min(xs), min(ys), max(xs), max(ys))        # kept when the face is lost
        done, result = self._worker.poll()
        if done:
            self._last_detections, belt = result
            if belt is not None:
                self._belt_looks.append((now, belt[0]))
                self._belt_det = belt[1] if belt[0] >= self.belt_conf else None
        if self._frame_i % self.every_n == 0 and not self._worker.busy:
            look = self.check_seatbelt and now - self._last_belt_look >= self.belt_every
            if look:
                self._last_belt_look = now
            self._worker.start((clean_frame if clean_frame is not None else frame).copy(),
                               self._face_box if look else None)
        self._frame_i += 1
        detections = self._last_detections + ([self._belt_det] if self._belt_det else [])

        # 2) the main behavior = the highest-confidence detection that is NOT the seatbelt
        actions = [d for d in detections if d["behavior"] != "Seatbelt"]
        top = max(actions, key=lambda d: d["confidence"]) if actions else None
        behavior   = top["behavior"] if top else None
        confidence = top["confidence"] if top else 0.0

        # 3) timer: how long has this same behavior been going on?
        if behavior != self.current_behavior:      # behavior changed (or stopped)
            self.current_behavior = behavior
            self.behavior_start   = now if behavior else None
        active_for = (now - self.behavior_start) if self.behavior_start else 0.0
        warning = behavior is not None and active_for >= self.warn_after

        # 4) seatbelt: is a belt visible? how long since we last saw one?
        while self._belt_looks and now - self._belt_looks[0][0] > self.belt_window:
            self._belt_looks.popleft()
        hits = [t for t, c in self._belt_looks if c >= self.belt_conf]
        seatbelt_on = len(hits) >= self.belt_hits
        if seatbelt_on:
            self.last_seatbelt_seen = hits[-1]
        no_seatbelt_for = 0.0 if seatbelt_on else now - self.last_seatbelt_seen
        seatbelt_warning = self.check_seatbelt and no_seatbelt_for >= self.seatbelt_warn_after

        # 5) draw
        self._draw(frame, detections)
        if warning and behavior != "Eating":       # eating is minor: state_classifier.py warns after 10 s
            cv.putText(frame, f"{behavior}: {active_for:.1f}s", (30, 210),   # 150/180 = head pose
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if seatbelt_warning:
            cv.putText(frame, f"NO SEATBELT: {no_seatbelt_for:.0f}s", (30, 240),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return {
            "behavior":   behavior,     # 'Eating', 'Drinking', 'Using Phone', 'Smoking', or None
            "class_name": top["class_name"] if top else None,
            "confidence": confidence,
            "active_for": active_for,   # seconds this behavior has lasted
            "warning":    warning,      # True once active_for >= warn_after
            "detections": detections,   # all boxes this frame (for logging or debugging)
            "seatbelt_on":      seatbelt_on,       # found in 2+ looks of the last 4 s
            "seatbelt_conf":    max((c for _, c in self._belt_looks), default=0.0),
            "no_seatbelt_for":  no_seatbelt_for,   # seconds since a belt was last seen
            "seatbelt_warning": seatbelt_warning,  # True after seatbelt_warn_after seconds without a belt
        }

    def close(self):
        self._worker.close()

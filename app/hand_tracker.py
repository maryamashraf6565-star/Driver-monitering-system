"""
hand_tracker.py
---------------
ONE MediaPipe Hand Landmarker (21 points per hand, up to 2 hands) that gives two results:

  A) HANDS ON THE WHEEL
     - The app learns the WHEEL AREA, not the position of the hands: as soon as hands are seen
       below the face (at any moment, no time limit) it works out where the wheel must be. The
       area covers the whole wheel: both sides (also if one hand is seen) and up to the top, so
       the hands can move around the rim while turning.
     - Each frame a hand is on the wheel if it is inside that area AND not at the mouth AND not
       holding something YOLO sees (phone, cup, food, cigarette).
       wheel_status = "Both" / "One" / "Off"
     - "Off" for longer than off_warn_after seconds -> HANDS OFF WHEEL warning.
     - A hand SEEN somewhere else counts as gone after grace_s. A hand that just disappears
       (MediaPipe loses it: dark, blur, hidden by the rim) is still counted for lost_s.
     - Until hands are seen the status is "Unchecked" (no false alarms if the camera cannot
       see the wheel). The area is saved and used again if no hands are seen for 10 s.
     - LIMIT: the wheel itself is not detected. A hand resting in front of the chest, inside the
       area, also counts as "on the wheel".
     - Press 'w' at any time to learn the area again (e.g. after moving the camera).

  B) HAND-TO-MOUTH RULES (eating / drinking without trusting YOLO alone)
     - A hand closer to the mouth than mouth_dist face-widths = contact.
     - During contact (and 2 s before) we note if YOLO saw food (Eating box) or a cup
       (Drinking box) near the hand or the mouth.
     - After the hand leaves, we watch the jaw for chew_window seconds:
       chewing = a regular up-down jaw rhythm of 0.8 - 2.5 per second, at least 3 cycles.
     - Decision:  cup seen and no chewing           -> "Drinking"
                  food seen or chewing (contact>=0.5s) -> "Eating"
                  hand at mouth >= 2 s, nothing else   -> "Hand at mouth" (unknown, no alert)
     - The label is held for hold_s seconds so state_classifier.py can show / log it.

Needs the model file hand_landmarker.task (next to face_landmarker.task, downloaded automatically the first time).
Distances are divided by the face width, so it works at any distance from the camera.
"""

import json
import os
import time
import urllib.request
from collections import deque

import cv2 as cv
import numpy as np
import mediapipe as mp

from background import Background


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")   # next to face_landmarker.task
DEFAULT_ZONE_FILE = os.path.join(SCRIPT_DIR, "..", "data", "wheel_zone.json")

# face landmark numbers (MediaPipe Face Landmarker, 478 points)
FACE_LEFT, FACE_RIGHT = 234, 454      # sides of the face -> face width
LIP_TOP, LIP_BOTTOM = 13, 14          # mouth centre
NOSE_TIP, CHIN = 1, 152               # jaw signal for chewing

# hand landmark numbers
WRIST, INDEX_MCP, PINKY_MCP = 0, 5, 17
FINGER_TIPS = [4, 8, 12, 16, 20]

MIN_CALIB_POINTS = 10                 # hand positions needed to learn the wheel zone
CHEW_MIN_STD = 0.006                  # weakest jaw motion that can count as chewing


# =============================================================================================
# helpers
# =============================================================================================
def _ensure_model(path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[HandTracker] downloading hand model to {path} ...")
    urllib.request.urlretrieve(MODEL_URL, path)


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def chewing_test(times, values, f_min=0.8, f_max=2.5, min_cycles=3, min_std=CHEW_MIN_STD, rate=15.0):
    """
    times, values: the jaw signal (nose-to-chin distance / face width) after the hand left.
    Returns (is_chewing, cycles, frequency_hz, strength).
    """
    if len(times) < 10 or times[-1] - times[0] < 1.0:
        return False, 0, 0.0, 0.0
    t = np.arange(times[0], times[-1], 1.0 / rate)          # even steps (frames are not even)
    x = np.interp(t, times, values)
    k = int(rate * 0.75) | 1                                 # ~0.75 s moving average (odd length)
    trend = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    x = x - trend                                            # keep only the fast up-down motion
    strength = float(np.std(x))
    if strength < min_std:                                   # jaw does not move enough
        return False, 0, 0.0, strength
    dead = strength * 0.5                                    # ignore tiny wiggles around zero
    signs = [1 if v > dead else -1 for v in x if abs(v) > dead]
    crossings = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    cycles = crossings // 2
    freq = cycles / (t[-1] - t[0])
    ok = bool(cycles >= min_cycles and f_min <= freq <= f_max)
    return ok, cycles, float(freq), strength


def _boxes_near(detections, behavior, regions):
    """Best confidence of a `behavior` box that overlaps one of the regions (x1, y1, x2, y2)."""
    best = 0.0
    for d in detections or []:
        if d.get("behavior") != behavior or "box" not in d:
            continue
        bx1, by1, bx2, by2 = d["box"]
        for (x1, y1, x2, y2) in regions:
            if bx1 < x2 and bx2 > x1 and by1 < y2 and by2 > y1:
                best = max(best, float(d.get("confidence", 0.0)))
    return best


def _holding(center, detections):
    """True if the hand is at an object YOLO sees (phone, cup, food, cigarette)."""
    return any(d.get("behavior") != "Seatbelt" and "box" in d
               and d["box"][0] <= center[0] <= d["box"][2] and d["box"][1] <= center[1] <= d["box"][3]
               for d in detections or [])


# =============================================================================================
# the tracker
# =============================================================================================
class HandTracker:
    def __init__(self,
                 check_wheel=True,           # car = True, desk = False (same as the seatbelt check)
                 saved_after_s=10.0,         # no hands seen this long at the start -> use the saved area
                 off_warn_after=2.0,         # no hand on the wheel this long -> warning
                 grace_s=0.4,                # a hand seen elsewhere this long counts as gone
                 lost_s=2.0,                 # a hand that disappeared is still counted this long
                 mouth_dist=0.25,            # hand closer than 0.25 face widths -> at the mouth
                 chew_window=3.0,            # seconds of jaw signal checked after the hand leaves
                 hold_s=5.0,                 # how long a decided label (Eating...) stays active
                 every_n=1,                  # run the model every N frames (2 if FPS is low)
                 min_conf=0.4,               # lower = finds hands better in the dark, more mistakes
                 zone_file=DEFAULT_ZONE_FILE,
                 model_path=None):
        self.check_wheel = check_wheel
        self.saved_after_s = saved_after_s
        self.off_warn_after = off_warn_after
        self.grace_s = grace_s
        self.lost_s = lost_s
        self.mouth_dist = mouth_dist
        self.chew_window = chew_window
        self.hold_s = hold_s
        self.every_n = max(1, every_n)
        self.zone_file = zone_file

        self.landmarker = None
        if model_path is not False:                     # False = no model (used by the tests)
            path = model_path or DEFAULT_MODEL_PATH
            _ensure_model(path)
            opts = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=path),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=min_conf,
                min_hand_presence_confidence=min_conf,
                min_tracking_confidence=min_conf)
            self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        self._last_ts_ms = -1
        self._frame_i = 0
        self._last_hands = []
        self._worker = Background(self._run_model)

        # ---- wheel state ----
        self.zone = None                 # (x1, y1, x2, y2) in pixels
        self.expected_hands = 0          # hands seen on the wheel during calibration (1 or 2)
        self._calib_start = None
        self._calib_points = []          # (x, y, face x, face width, mouth y) of every hand seen
        self._calib_hands = None
        self._calib_first = None         # when the first hand was seen
        self._calib_max_hands = 0
        self._calibrated = not check_wheel
        self._saved_tried = False
        self._on_history = deque()       # (time, hands_on) for the flicker guard
        self._off_since = None
        self._last_on = None             # last moment a hand was seen on the wheel
        self._seen_off_wheel = False     # was a hand SEEN elsewhere during this off period?

        # ---- mouth state ----
        self._contact_start = None
        self._contact_food = 0.0
        self._contact_cup = 0.0
        self._recent_objects = deque()   # (time, food_conf, cup_conf) near hand/mouth, last 2 s
        self._pending = None             # contact that ended, waiting for the chewing window
        self._jaw = deque()              # (time, jaw value), last ~8 s
        self._label = None
        self._label_until = 0.0
        self._label_conf = None
        self._label_since = None

    # -----------------------------------------------------------------------------------------
    def recalibrate(self):
        """Learn the wheel zone again (press 'w')."""
        if not self.check_wheel:
            return
        self._calibrated = False
        self._calib_start = None
        self._calib_points = []
        self._calib_first = None
        self._calib_max_hands = 0
        self._saved_tried = True         # learn it really new, do not fall back to the saved area
        self._on_history.clear()
        self._off_since = self._last_on = None
        print("[HandTracker] learning the wheel area again: hold the wheel")

    def _next_timestamp_ms(self):
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def _detect(self, clean):
        """Newest hands. The model runs in the background (at most every N frames)."""
        done, hands = self._worker.poll()
        if done:
            self._last_hands = hands
        if self._frame_i % self.every_n == 0 and self.landmarker is not None:
            self._worker.start(clean.copy())
        self._frame_i += 1
        return self._last_hands

    def _run_model(self, clean):
        """Returns a list of hands: {"points": 21 (x, y) pixels, "side": "Left"/"Right"}."""
        h, w = clean.shape[:2]
        rgb = cv.cvtColor(clean, cv.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._next_timestamp_ms())
        hands = []
        for i, lms in enumerate(res.hand_landmarks or []):
            side = res.handedness[i][0].category_name if res.handedness else "?"
            hands.append({"points": [(int(p.x * w), int(p.y * h)) for p in lms], "side": side})
        return hands

    # -----------------------------------------------------------------------------------------
    def process(self, frame, clean, face_points=None, obj_result=None):
        """
        frame       : image to draw on
        clean       : untouched camera image (the model runs on this)
        face_points : eye_result["landmarks"] from drowsiness.py (478 pixel points) or None
        obj_result  : result of object_detector.py (its "detections" boxes are used)
        """
        hands = self._detect(clean)
        return self.update(frame, hands, face_points, (obj_result or {}).get("detections"),
                           time.time())

    def update(self, frame, hands, face_points, detections, now):
        """All the logic (separate from the model, so it can be tested with fake hands)."""
        h, w = frame.shape[:2]

        # ---- face measures ------------------------------------------------------------
        face_w, mouth = 0.15 * w, None
        if face_points:
            face_w = max(_dist(face_points[FACE_LEFT], face_points[FACE_RIGHT]), 1.0)
            mouth = ((face_points[LIP_TOP][0] + face_points[LIP_BOTTOM][0]) / 2,
                     (face_points[LIP_TOP][1] + face_points[LIP_BOTTOM][1]) / 2)
            self._jaw.append((now, _dist(face_points[NOSE_TIP], face_points[CHIN]) / face_w))
        while self._jaw and now - self._jaw[0][0] > 8.0:
            self._jaw.popleft()

        # ---- every hand: where is it? --------------------------------------------------
        for hand in hands:
            pts = hand["points"]
            c = np.mean([pts[WRIST], pts[INDEX_MCP], pts[PINKY_MCP]], axis=0)
            hand["center"] = (float(c[0]), float(c[1]))
            hand["d_mouth"] = (min(_dist(pts[t], mouth) for t in FINGER_TIPS) / face_w
                               if mouth else None)
            hand["at_mouth"] = hand["d_mouth"] is not None and hand["d_mouth"] < self.mouth_dist
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            m = 0.3 * (max(xs) - min(xs) + 1)
            hand["box"] = (min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m)
            hand["holding"] = _holding(hand["center"], detections)
            # can this hand be on a wheel at all? (free, and below the mouth)
            hand["free"] = (not hand["at_mouth"] and not hand["holding"]
                            and (mouth is None or hand["center"][1] > mouth[1] + 0.5 * face_w))

        wheel = self._wheel(frame, hands, face_w, mouth, now)
        mouth_res = self._mouth(hands, mouth, face_w, detections, now)
        self._draw(frame, hands, wheel)
        result = {**wheel, **mouth_res, "hands_seen": len(hands)}
        return result

    # =============================================================================================
    # A) wheel
    # =============================================================================================
    def _wheel(self, frame, hands, face_w, mouth, now):
        h, w = frame.shape[:2]
        res = {"wheel_status": "Unchecked", "hands_on_wheel": None, "hands_off_for": 0.0,
               "hands_off_seen": False, "wheel_warning": False, "wheel_calibrating": False}
        if not self.check_wheel:
            return res

        # ---- calibration ----------------------------------------------------------------
        if not self._calibrated:
            if self._calib_start is None:
                self._calib_start = now
            free = [hd for hd in hands if hd["free"]]
            if free and hands is not self._calib_hands:          # count every model result once
                self._calib_hands = hands
                self._calib_first = self._calib_first or now
                self._calib_points += [(*hd["center"], mouth[0] if mouth else w / 2, face_w,
                                        mouth[1] if mouth else 0.4 * h) for hd in free]
                self._calib_max_hands = max(self._calib_max_hands, len(free))
            waited = now - self._calib_start
            # 2 s of hands, so that one quick gesture does not decide where the wheel is
            if len(self._calib_points) >= MIN_CALIB_POINTS and now - self._calib_first >= 2.0:
                self._learn_area(w, h)
            elif waited >= self.saved_after_s and not self._saved_tried:
                self._saved_tried = True
                saved = self._load_zone(w, h)
                if saved:
                    self.zone, self.expected_hands = saved
                    self._calibrated = True
                    print("[HandTracker] no hands seen yet -> using the saved wheel area")
                else:
                    print("[HandTracker] no hands seen yet -> wheel Unchecked until they are "
                          "(lower the camera if your hands are not in the picture)")
            if not self._calibrated:
                if waited < self.saved_after_s:
                    cv.putText(frame, "Show your hands on the wheel", (30, 300),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                res["wheel_calibrating"] = True
                return res

        # ---- hands on the wheel this frame ----------------------------------------------
        x1, y1, x2, y2 = self.zone
        on_now = sum(1 for hd in hands if hd["free"]
                     and x1 <= hd["center"][0] <= x2 and y1 <= hd["center"][1] <= y2)
        elsewhere = len(hands) - on_now

        # on_short = most hands on the wheel in the last grace_s seconds; hands that were there in
        # the last lost_s seconds and are not seen elsewhere now only disappeared -> still counted
        self._on_history.append((now, on_now))
        while self._on_history and now - self._on_history[0][0] > self.lost_s:
            self._on_history.popleft()
        on_short = max(n for t, n in self._on_history if now - t <= self.grace_s)
        on_long = max(n for _, n in self._on_history)
        on = on_short + max(0, on_long - on_short - elsewhere)

        if on_now > 0:
            self._last_on = now
        if on == 0:
            if self._off_since is None:            # it really started when the last hand left
                self._off_since, self._seen_off_wheel = self._last_on or now, False
            self._seen_off_wheel |= elsewhere > 0
            off_for = now - self._off_since
        else:
            self._off_since, off_for = None, 0.0

        res.update(
            wheel_status="Both" if on >= 2 else ("One" if on == 1 else "Off"),
            hands_on_wheel=on,
            hands_off_for=off_for,
            hands_off_seen=self._seen_off_wheel if on == 0 else False,  # True = we SAW the hand elsewhere
            wheel_warning=off_for >= self.off_warn_after,
        )
        return res

    def _learn_area(self, w, h):
        """Hand positions -> the area of the WHOLE wheel (x1, y1, x2, y2)."""
        pts = np.array(self._calib_points)
        xs, ys = pts[:, 0], pts[:, 1]
        face_x, face_w, mouth_y = np.median(pts[:, 2]), np.median(pts[:, 3]), np.median(pts[:, 4])
        # centre: between the two hands, or in front of the driver if only one hand is visible
        cx = (np.percentile(xs, 5) + np.percentile(xs, 95)) / 2 if self._calib_max_hands >= 2 else face_x
        half = max(np.percentile(np.abs(xs - cx), 95) + 0.6 * face_w, 1.5 * face_w)
        # the hands can move up to the top of the rim, but never as high as the chin
        top = max(np.percentile(ys, 5) - 0.7 * half, mouth_y + 0.5 * face_w)
        self.zone = (int(max(0, cx - half)), int(max(0, top)), int(min(w - 1, cx + half)), h - 1)
        self.expected_hands = max(1, min(2, self._calib_max_hands))
        self._calibrated = True
        self._save_zone(w, h)
        print(f"[HandTracker] wheel area {self.zone}, {self.expected_hands} hand(s) visible")

    def _save_zone(self, w, h):
        try:
            os.makedirs(os.path.dirname(self.zone_file), exist_ok=True)
            with open(self.zone_file, "w") as f:
                json.dump({"version": 2, "zone": self.zone, "expected_hands": self.expected_hands,
                           "size": [w, h]}, f)
        except OSError:
            pass

    def _load_zone(self, w, h):
        try:
            with open(self.zone_file) as f:
                d = json.load(f)
            if d.get("size") == [w, h] and d.get("version") == 2:    # 1 = only the spot of the hands
                return tuple(d["zone"]), d.get("expected_hands", 1)
        except (OSError, ValueError, KeyError):
            pass
        return None

    # =============================================================================================
    # B) hand to mouth
    # =============================================================================================
    def _mouth(self, hands, mouth, face_w, detections, now):
        at_mouth = [hd for hd in hands if hd["at_mouth"]]

        # objects near the hands / mouth (remember the last 2 s: the mouth hides the food at contact)
        regions = [hd["box"] for hd in hands]
        if mouth:
            r = 0.4 * face_w
            regions.append((mouth[0] - r, mouth[1] - r, mouth[0] + r, mouth[1] + r))
        food = _boxes_near(detections, "Eating", regions)
        cup = _boxes_near(detections, "Drinking", regions)
        self._recent_objects.append((now, food, cup))
        while self._recent_objects and now - self._recent_objects[0][0] > 2.0:
            self._recent_objects.popleft()

        event = None
        if at_mouth:
            if self._contact_start is None:                       # contact begins
                self._contact_start = now
                self._contact_food = max(f for _, f, _ in self._recent_objects)
                self._contact_cup = max(c for _, _, c in self._recent_objects)
                self._pending = None                              # a new bite cancels the old wait
            self._contact_food = max(self._contact_food, food)
            self._contact_cup = max(self._contact_cup, cup)
        elif self._contact_start is not None:                     # contact ends -> wait for chewing
            self._pending = {"start": self._contact_start, "release": now,
                             "contact_s": now - self._contact_start,
                             "food": self._contact_food, "cup": self._contact_cup}
            self._contact_start = None

        if self._pending and now - self._pending["release"] >= self.chew_window:
            event = self._decide(self._pending)
            self._pending = None
            if event["label"]:
                if event["label"] != self._label:
                    self._label_since = event["start"]          # duration counts from the first bite
                self._label, self._label_until = event["label"], now + self.hold_s
                self._label_conf = event["confidence"]

        contact_for = now - self._contact_start if self._contact_start else 0.0
        if self._label and now > self._label_until:
            self._label = None
        return {
            "hand_at_mouth": bool(at_mouth),
            "mouth_contact_for": contact_for,
            "d_mouth": min((hd["d_mouth"] for hd in at_mouth), default=None),
            "mouth_label": self._label,          # "Eating" / "Drinking" / "Hand at mouth" / None
            "mouth_label_conf": self._label_conf if self._label else None,
            "mouth_label_for": (now - self._label_since) if self._label else 0.0,
            "mouth_event": event,                # dict on the frame a decision is made, else None
        }

    def _decide(self, p):
        jaw = [(t, v) for t, v in self._jaw if p["release"] <= t <= p["release"] + self.chew_window]
        chewing, cycles, freq, strength = chewing_test([t for t, _ in jaw], [v for _, v in jaw])
        food, cup = p["food"] > 0, p["cup"] > 0
        if cup and not chewing:
            label = "Drinking"
        elif (food or chewing) and p["contact_s"] >= 0.5:
            label = "Eating"
        elif p["contact_s"] >= 2.0:
            label = "Hand at mouth"
        else:
            label = None                         # short touch: scratching, wiping ... ignore
        # confidence: the YOLO box that supports the label, or the jaw motion (0.5 = just enough
        # motion to count as chewing, 1 = twice that or more)
        chew_conf = min(0.5 * strength / CHEW_MIN_STD, 1.0) if chewing else 0.0
        conf = {"Drinking": p["cup"], "Eating": max(p["food"], chew_conf)}.get(label)
        return {"label": label, "confidence": conf, "start": p["start"], "contact_s": round(p["contact_s"], 2),
                "food_conf": round(p["food"], 2), "cup_conf": round(p["cup"], 2),
                "chewing": chewing, "chew_cycles": cycles, "chew_hz": round(freq, 2),
                "chew_strength": round(strength, 4)}

    # =============================================================================================
    def _draw(self, frame, hands, wheel):
        # text lines 300 and 330: the lines 30-270 are used by the other detectors
        if self.zone and self.check_wheel and not wheel["wheel_calibrating"]:
            x1, y1, x2, y2 = self.zone
            cv.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 0), 1)
        for hd in hands:
            color = (0, 140, 255) if hd["at_mouth"] else (200, 200, 0)
            for p in hd["points"]:
                cv.circle(frame, p, 2, color, -1)
        if wheel["wheel_warning"]:
            cv.putText(frame, f"HANDS OFF WHEEL: {wheel['hands_off_for']:.1f}s", (30, 300),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if self._label:
            cv.putText(frame, f"Hands: {self._label}", (30, 330),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

    def close(self):
        self._worker.close()
        if self.landmarker is not None:
            self.landmarker.close()

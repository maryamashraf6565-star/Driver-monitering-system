"""
state_classifier.py
-------------------
Combines the results of all detectors into ONE driver state per frame:

    Drowsy > Using Phone > Drinking > Eating > Smoking > Distracted > Normal
    (+ "No Face" when nobody is in front of the camera)

Why this order (priority = which one wins when two happen at once):
  - Drowsy first: eyes closed is the most dangerous.
  - Object actions (phone, drinking, eating, smoking) BEFORE Distracted: drinking tilts the head
    up and texting bends it down, so head pose would also fire. The object tells us WHY the
    head moved, which is the more useful label.
  - Distracted (looking away / head down) when no object explains it, e.g. texting with the
    phone out of view, or looking at a passenger.

The seatbelt and the hands on the wheel are NOT states, because they happen at the same time as
one (e.g. Eating + hands off). They are reported next to the state (seatbelt_status, wheel_status)
and logger.py saves them as their own rows: "No Seatbelt" / "Hands Off Wheel".

Eating / Drinking come from YOLO or, when YOLO misses them, from the hand-to-mouth rules of
hand_tracker.py (state_source says which one).

It uses the detectors' own "warning" flags, so a state only appears after its threshold
(eyes 1.5 s, head 2 s, object 1 s). "state_for" is the detector's own timer, so it already
INCLUDES that warm-up time (the full real duration).

Looking DOWN at a phone / food lowers the eyelids, so EAR drops and it looks like closed eyes.
So while an object action is active, Drowsy only wins if the eyes stay closed for longer
(drowsy_override_s, default 3 s) - real eye closure, not just looking down.
"""

import time

import cv2 as cv


STATES = ["Normal", "Drowsy", "Distracted", "Using Phone", "Eating", "Drinking", "Smoking", "No Face"]

# Seconds a state must last before the driver is warned. States that are not listed warn at once
# (their detector already waited: eyes 1.5 s, head 2 s, object 1 s). "Normal" never warns.
ALERT_AFTER = {"Eating": 10.0, "No Face": 3.0}

COLORS = {                      # BGR colours for the on-screen banner
    "Normal":      (0, 170, 0),
    "Drowsy":      (0, 0, 255),
    "Using Phone": (0, 0, 255),
    "Drinking":    (0, 140, 255),
    "Eating":      (0, 140, 255),
    "Smoking":     (0, 140, 255),
    "Distracted":  (0, 0, 255),
    "No Face":     (128, 128, 128),
}


class StateClassifier:
    """Rules: every frame -> one state. (Durations are counted by the detectors; only the time in
    the current state is remembered here, for ALERT_AFTER.)"""

    def __init__(self, check_seatbelt=True, drowsy_override_s=3.0):
        self.check_seatbelt = check_seatbelt
        self.drowsy_override_s = drowsy_override_s   # eyes closed this long beat an object action
        self._state, self._since = None, 0.0         # current state and when it started

    @staticmethod
    def _confidence(state, eye, pose, conf):
        """0-1 for every state. YOLO states: the model's confidence. Drowsy / Distracted / Normal have
        no model, so it is the distance to the limit: 0.5 = exactly at the limit, 1 = clearly past it.
        None while calibrating (no personal limits yet) and for No Face (nothing is measured)."""
        ear, base, limit = eye.get("avg_ear"), eye.get("baseline_ear"), eye.get("close_thresh")
        closed = None                          # 0 = open as usual, 0.5 = at the limit, 1 = closed
        if None not in (ear, base, limit) and base > limit:
            closed = min(max(0.5 + 0.5 * (limit - ear) / (base - limit), 0.0), 1.0)
        away = pose.get("away_score")
        if state == "Drowsy":
            return closed
        if state == "Distracted":
            return away
        if state == "Normal":                  # eyes open AND head forward -> the weaker of the two
            return None if closed is None or away is None else 1.0 - max(closed, away)
        return conf

    def process(self, frame, eye, pose, obj, hands=None):
        """
        eye   : result dict of drowsiness.py
        pose  : result dict of head_pose.py
        obj   : result dict of object_detector.py
        hands : result dict of hand_tracker.py (optional)
        Returns a result dict and draws a state banner on the frame.
        """
        face = eye.get("face_found", False)
        behavior = obj.get("behavior") if obj.get("warning") else None

        hands = hands or {}
        source = "yolo"
        # YOLO missed it, but the hand-to-mouth rules decided Eating / Drinking -> use that
        if behavior is None and hands.get("mouth_label") in ("Eating", "Drinking"):
            behavior, source = hands["mouth_label"], "hand_rules"

        object_active = behavior in ("Using Phone", "Drinking", "Eating", "Smoking")
        drowsy = eye.get("drowsy") and (not object_active
                                        or eye.get("closed_for", 0.0) >= self.drowsy_override_s)

        if drowsy:
            state, state_for, conf = "Drowsy", eye.get("closed_for", 0.0), None
        elif object_active and source == "yolo":
            state, state_for, conf = behavior, obj.get("active_for", 0.0), obj.get("confidence")
        elif object_active:
            state, state_for, conf = behavior, hands.get("mouth_label_for", 0.0), hands.get("mouth_label_conf")
        elif pose.get("distracted"):
            state, state_for, conf = "Distracted", pose.get("head_away_for", 0.0), None
        elif not face:
            state, state_for, conf = "No Face", 0.0, None
        else:
            state, state_for, conf = "Normal", 0.0, None

        conf = self._confidence(state, eye, pose, conf)
        if drowsy:
            source = "ear"
        elif not object_active:
            source = {"Distracted": "head_pose", "Normal": "ear+head_pose"}.get(state)

        # state_alert = the driver is being warned about this state (or the eyes / head) right now
        now = time.time()
        if state != self._state:
            self._state, self._since = state, now
        lasted = now - self._since
        late_alert = state in ALERT_AFTER and lasted > ALERT_AFTER[state]
        state_alert = bool(late_alert or (state not in ALERT_AFTER and state != "Normal")
                           or eye.get("drowsy") or pose.get("distracted"))
        if late_alert:
            cv.putText(frame, f"{state.upper()} TOO LONG: {lasted:.0f}s", (30, 210),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if not self.check_seatbelt:
            seatbelt, seatbelt_warning = "Unchecked", False      # never warn when the check is off
        else:
            seatbelt = "On" if obj.get("seatbelt_on") else "Off"
            seatbelt_warning = bool(obj.get("seatbelt_warning", False))

        wheel = hands.get("wheel_status", "Unchecked")
        belt_text = seatbelt if seatbelt == "Unchecked" else f"{seatbelt} ({obj.get('seatbelt_conf', 0.0):.2f})"
        self._draw(frame, state, state_for, belt_text, seatbelt_warning,
                   wheel, bool(hands.get("wheel_warning")))

        return {
            "state":            state,          # one of STATES
            "state_for":        state_for,      # seconds (detector's own timer, incl. warm-up)
            "confidence":       conf,           # 0-1, see _confidence()
            "alert":            state_alert or bool(hands.get("wheel_warning")),
            "state_alert":      state_alert,    # the same without the hands-off-wheel warning
            "seatbelt_status":  seatbelt,       # "On", "Off" or "Unchecked"
            "seatbelt_warning": seatbelt_warning,
            "no_seatbelt_for":  obj.get("no_seatbelt_for", 0.0),
            "head_direction":   pose.get("head_direction"),
            "ear":              eye.get("avg_ear"),
            "state_source":     source,         # "yolo", "hand_rules", "ear", "head_pose", "ear+head_pose"
            "wheel_status":     wheel,          # "Both", "One", "Off" or "Unchecked"
            "hands_off_for":    hands.get("hands_off_for", 0.0),
            "wheel_warning":    bool(hands.get("wheel_warning")),
            "hand_at_mouth":    bool(hands.get("hand_at_mouth")),
        }

    @staticmethod
    def _draw(frame, state, state_for, seatbelt, seatbelt_warning,
              wheel="Unchecked", wheel_warning=False):
        """Big banner in the bottom-left corner, so it never overlaps the detectors' own text."""
        h = frame.shape[0]
        text = state if state in ("Normal", "No Face") else f"{state} ({state_for:.1f}s)"
        color = COLORS.get(state, (255, 255, 255))
        cv.rectangle(frame, (10, h - 60), (330, h - 10), color, -1)
        cv.putText(frame, text, (20, h - 27), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        belt_color = (0, 0, 255) if seatbelt_warning else (200, 200, 200)
        cv.putText(frame, f"Seatbelt: {seatbelt}", (345, h - 27),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, belt_color, 2)
        wheel_color = (0, 0, 255) if wheel_warning else (200, 200, 200)
        cv.putText(frame, f"Wheel: {wheel}", (345, h - 52),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, wheel_color, 2)

"""
escalation.py
-------------
Emergency escalation when the driver does NOT respond to the drowsiness warning.

    Level 1  Drowsy state starts (eyes closed past the warning time)
             -> the normal warning (red text + beep from drowsiness.py); the reaction clock starts
    Level 2  eyes still closed `l2_after` s later
             -> big "ARE YOU OK? Press SPACE" box + repeating alarm
    Level 3  still no response `l3_after` s after level 2
             -> full-screen "EMERGENCY (SIMULATED)": contacting services, sending location,
                slowing vehicle. NOTHING real is called or controlled.

Response:
    level 1-2 : eyes open again (with a face in view) OR the SPACE key
    level 3   : only SPACE (the driver must actively confirm "I am OK")

Health profile (driver_condition): drivers with a condition escalate FASTER.
Every episode is returned once in result["episode"] (when it ends) so logger.py can save it:
reaction time = seconds from level 1 until the response.

It receives the frame, the state classifier result, the eye result and the pressed key.
It draws on the frame and RETURNS a result dict. It knows nothing about the camera.
"""

import time

import cv2 as cv

from drowsiness import AlertSound      # same winsound alert class as the other detectors


# seconds until level 2, and from level 2 until level 3
CONDITION_PROFILES = {
    "none":     {"l2_after": 3.0, "l3_after": 5.0},
    "diabetes": {"l2_after": 2.0, "l3_after": 3.0},   # hypoglycaemia can cause sudden loss of consciousness
    "heart":    {"l2_after": 2.0, "l3_after": 3.0},
    "epilepsy": {"l2_after": 1.5, "l3_after": 3.0},
}

SPACE = 32


class EscalationManager:
    def __init__(self, driver_condition="none", sound_path=None,
                 l2_repeat=1.0, l3_repeat=0.5):
        if driver_condition not in CONDITION_PROFILES:
            raise ValueError(f"driver_condition must be one of {list(CONDITION_PROFILES)}")
        self.condition = driver_condition
        prof = CONDITION_PROFILES[driver_condition]
        self.l2_after = prof["l2_after"]
        self.l3_after = prof["l3_after"]
        self.l2_repeat = l2_repeat          # alarm repeats every N s at level 2
        self.l3_repeat = l3_repeat          # ... and faster at level 3
        self.alarm = AlertSound(sound_path)

        self.level = 0
        self.t_start = None                 # level 1 began (reaction clock start)
        self.t_level = None                 # current level began
        self.max_level = 0
        self._last_beep = 0.0
        self.episodes = 0

    # ------------------------------------------------------------------------
    def _end_episode(self, now, response):
        ep = {
            "episode":         self.episodes + 1,
            "condition":       self.condition,
            "reaction_time_s": round(now - self.t_start, 2),
            "max_level":       self.max_level,
            "response":        response,          # "eyes_open" or "space"
            "emergency":       self.max_level >= 3,
            "start_time":      self.t_start,      # time.time() value
        }
        self.episodes += 1
        self.level, self.t_start, self.t_level, self.max_level = 0, None, None, 0
        return ep

    def _beep(self, now, every):
        if now - self._last_beep >= every:
            self.alarm.play()
            self._last_beep = now

    # ------------------------------------------------------------------------
    def process(self, frame, state_result, eye_result, key=None):
        """
        state_result : result of state_classifier.py   (uses ["state"])
        eye_result   : result of drowsiness.py         (uses ["eyes_closed"], ["face_found"])
        key          : the key code from cv.waitKey (or None)
        """
        now = time.time()
        drowsy = state_result.get("state") == "Drowsy"
        face = eye_result.get("face_found", False)
        eyes_open = face and not eye_result.get("eyes_closed", False)   # no face != eyes open
        space = key == SPACE
        episode = None

        if self.level == 0:
            if drowsy:
                self.level, self.max_level = 1, 1
                self.t_start = self.t_level = now
        elif self.level in (1, 2):
            if eyes_open or space:
                episode = self._end_episode(now, "space" if space else "eyes_open")
            elif self.level == 1 and now - self.t_level >= self.l2_after:
                self.level, self.max_level, self.t_level = 2, 2, now
                print(f"[Escalation] LEVEL 2 - no response for {now - self.t_start:.1f}s")
            elif self.level == 2 and now - self.t_level >= self.l3_after:
                self.level, self.max_level, self.t_level = 3, 3, now
                print(f"[Escalation] LEVEL 3 - EMERGENCY (simulated) after {now - self.t_start:.1f}s")
        elif self.level == 3:
            if space:
                episode = self._end_episode(now, "space")

        if self.level == 2:
            self._beep(now, self.l2_repeat)
        elif self.level == 3:
            self._beep(now, self.l3_repeat)

        self._draw(frame, now)

        return {
            "level":            self.level,                     # 0 = nothing, 1-3 = escalation
            "condition":        self.condition,
            "unresponsive_for": round(now - self.t_start, 2) if self.t_start else 0.0,
            "emergency":        self.level == 3,
            "episode":          episode,     # dict only on the frame an episode ends, else None
        }

    # ------------------------------------------------------------------------
    def _draw(self, frame, now):
        h, w = frame.shape[:2]
        if self.condition != "none":
            cv.putText(frame, f"Profile: {self.condition}", (w - 220, 60),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

        if self.level == 2:
            cv.rectangle(frame, (w // 2 - 230, h // 2 - 50), (w // 2 + 230, h // 2 + 50), (0, 215, 255), -1)
            cv.putText(frame, "ARE YOU OK?", (w // 2 - 120, h // 2 - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
            cv.putText(frame, "Open your eyes or press SPACE", (w // 2 - 205, h // 2 + 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

        elif self.level == 3:
            overlay = frame.copy()
            cv.rectangle(overlay, (0, 0), (w, h), (0, 0, 200), -1)
            cv.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
            lines = [("EMERGENCY (SIMULATED)", 1.1, 3),
                     ("Contacting emergency services...", 0.7, 2),
                     ("Sending location...", 0.7, 2),
                     ("Slowing vehicle...", 0.7, 2),
                     (f"Driver profile: {self.condition}", 0.6, 1),
                     ("Press SPACE if you are OK", 0.7, 2)]
            y = h // 2 - 110
            for text, scale, thick in lines:
                cv.putText(frame, text, (40, y), cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick)
                y += 45

    def close(self):
        self.alarm.close()

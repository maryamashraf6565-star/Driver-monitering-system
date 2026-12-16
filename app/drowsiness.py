"""
drowsiness.py  (Option B: new MediaPipe Tasks API, works on Python 3.13 / 3.14)
------------------------------------------------------------------------------
Everything about the eyes:
  - MediaPipe Face Landmarker (478 face points + 52 "blendshape" scores)
  - Eye Aspect Ratio (EAR)
  - personal calibration of the EAR threshold (first few seconds)
  - blink counting with two thresholds (hysteresis) -> no double counts
  - eye-closed timer and drowsiness alert (sound via winsound, built into Windows)

It receives a frame from main.py, draws on it, and RETURNS a result dict.
That dict is what later files (state_classifier.py, logger.py) will use.
The dict also carries the face landmarks (result["landmarks"]) so that head_pose.py
can reuse them instead of running MediaPipe a second time.

This file knows NOTHING about the camera or the window.
"""

import os
import sys
import math
import time
import statistics
import urllib.request

import cv2 as cv
import mediapipe as mp


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Official Face Landmarker model (about 3.7 MB). Downloaded once, then reused.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "face_landmarker.task")


# =============================================================================================
# 1) EAR formula (unchanged)
# =============================================================================================
def ear(eye, face):
    v1 = math.dist(face[eye[1]], face[eye[5]])
    v2 = math.dist(face[eye[2]], face[eye[4]])
    h  = math.dist(face[eye[0]], face[eye[3]])
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


# =============================================================================================
# 2) Alert sound with winsound (comes with Python on Windows, nothing to install)
# =============================================================================================
class AlertSound:
    def __init__(self, sound_path=None):
        if sound_path is None:
            sound_path = os.path.join(SCRIPT_DIR, "alert.wav")
        self.sound_path = sound_path
        self.enabled = True
        self.use_file = True

        if not sys.platform.startswith("win"):
            print("[AlertSound] winsound only works on Windows. Sound disabled.")
            self.enabled = False
        elif not os.path.exists(sound_path):
            # no file -> still make a noise: use a built-in Windows sound instead
            print(f"[AlertSound] File not found: {sound_path}. Using the Windows alert sound.")
            self.use_file = False

    def play(self):
        if not self.enabled:
            return
        import winsound
        # SND_ASYNC = play in the background, so the video does not freeze
        if self.use_file:
            winsound.PlaySound(self.sound_path,
                               winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)

    def close(self):
        if self.enabled:
            import winsound
            winsound.PlaySound(None, 0)   # stop any sound still playing


# =============================================================================================
# 3) Face Landmarker setup (the "new" MediaPipe way)
# =============================================================================================
def _ensure_model(model_path):
    """Downloads face_landmarker.task the first time, if it is not there yet."""
    if os.path.exists(model_path):
        return
    print(f"[FaceLandmarker] Downloading model to {model_path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("[FaceLandmarker] Download complete.")
    except Exception as e:
        raise RuntimeError(
            f"Could not download the model ({e}).\n"
            f"Download it manually from:\n  {MODEL_URL}\n"
            f"and save it as:\n  {model_path}"
        )


def _create_face_landmarker(model_path):
    """Builds the Face Landmarker in VIDEO mode (it tracks the face between frames)."""
    _ensure_model(model_path)

    BaseOptions           = mp.tasks.BaseOptions
    FaceLandmarker        = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode           = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,      # frames come one after another from a video
        num_faces=1,                         # only the driver
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,        # gives eyeBlinkLeft / eyeBlinkRight scores
    )
    return FaceLandmarker.create_from_options(options)


# =============================================================================================
# 4) The detector
# =============================================================================================
class DrowsinessDetector:
    """Keeps the blink/closure state between frames."""

    LEFT_EYE  = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def __init__(self,
                 warn_after=1.5, alert_after=2.0,
                 calib_seconds=3.0,
                 close_ratio=0.75, open_ratio=0.85,
                 default_close_thresh=0.21, default_open_thresh=0.24,
                 sound_path=None, model_path=None):
        self.landmarker  = _create_face_landmarker(model_path or DEFAULT_MODEL_PATH)
        self.alert_sound = AlertSound(sound_path)
        self._last_ts_ms = -1      # VIDEO mode needs timestamps that always increase

        # ---- state variables -------------------------------------------------
        self.blink_count  = 0
        self.eye_closed   = False   # are the eyes currently counted as closed?
        self.alert_played = False
        self.start_time   = None    # when did the current closure start?
        # -----------------------------------------------------------------------

        self.warn_after  = warn_after    # seconds before the on-screen warning
        self.alert_after = alert_after   # seconds before the sound

        # ---- calibration + hysteresis -----------------------------------------
        self.calib_seconds = calib_seconds
        self.close_ratio   = close_ratio   # closed when EAR < 75% of your open EAR
        self.open_ratio    = open_ratio    # open again when EAR > 85% of your open EAR
        self.calib_values  = []
        self.calib_start   = None
        self.calibrated    = False
        self.baseline_ear  = None
        self.close_thresh  = default_close_thresh   # used until calibration finishes
        self.open_thresh   = default_open_thresh
        # -----------------------------------------------------------------------

    # ------------------------------------------------------------------------
    def _next_timestamp_ms(self):
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts_ms:          # two frames in the same millisecond
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def _get_face_points(self, frame):
        """
        Returns (face_points, landmarks_px, blink_scores) or (None, None, None) if no face.
          face_points  = list of 478 (x, y) INT pixel points, same format ear() uses
          landmarks_px = list of 478 (x, y) FLOAT pixel points (not rounded) -> for
                         head_pose.py, where rounding would make the angles jittery
          blink_scores = {"left": 0..1, "right": 0..1} from MediaPipe's blendshapes
        """
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB) # OpenCV is BGR, MediaPipe wants RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        result = self.landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        if not result.face_landmarks:
            return None, None, None

        h, w = frame.shape[:2]
        landmarks = result.face_landmarks[0]                        # first (only) face
        landmarks_px = [(p.x * w, p.y * h) for p in landmarks]     # 0..1 -> pixels (float)
        face = [(int(x), int(y)) for x, y in landmarks_px]         # rounded for drawing/EAR

        blink = {"left": None, "right": None}
        if result.face_blendshapes:
            for c in result.face_blendshapes[0]:
                # MediaPipe names are from the person's point of view
                if c.category_name == "eyeBlinkLeft":
                    blink["left"] = c.score
                elif c.category_name == "eyeBlinkRight":
                    blink["right"] = c.score
        return face, landmarks_px, blink

    def _calibrate(self, avgEAR, frame):
        """Collects open-eye EAR for `calib_seconds`, then sets personal thresholds."""
        if self.calib_start is None:
            self.calib_start = time.time()
        self.calib_values.append(avgEAR)

        left = self.calib_seconds - (time.time() - self.calib_start)
        cv.putText(frame, f"Calibrating... keep eyes open ({max(left, 0):.1f}s)", (30, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        if left <= 0 and len(self.calib_values) >= 10:
            # median ignores the few blinks that happen during calibration
            baseline = statistics.median(self.calib_values)
            if baseline > 0.15:                       # sanity check
                self.baseline_ear = baseline
                self.close_thresh = self.close_ratio * baseline
                self.open_thresh  = self.open_ratio  * baseline
            else:
                print("[Calibration] Baseline EAR too low, keeping default thresholds.")
            self.calibrated = True
            print(f"[Calibration] baseline={self.baseline_ear} "
                  f"close<{self.close_thresh:.3f} open>{self.open_thresh:.3f}")

    # ------------------------------------------------------------------------
    def process(self, frame):
        """
        Runs one frame through Face Landmarker + EAR + blink/drowsiness logic.
        Draws on `frame` and returns a result dict.
        """
        result = {
            "face_found":   False,
            "calibrating":  not self.calibrated,
            "left_ear":     None,
            "right_ear":    None,
            "avg_ear":      None,
            "blink_score":  None,    # MediaPipe's own blink score (0 open .. 1 closed)
            "baseline_ear": self.baseline_ear,
            "close_thresh": self.close_thresh,
            "blink_count":  self.blink_count,
            "eyes_closed":  False,
            "closed_for":   0.0,     # seconds the eyes have been closed
            "drowsy":       False,   # True once closed_for > warn_after
            "alert":        False,   # True on the frame the sound is played
            "landmarks":    None,    # 478 float (x, y) pixel points -> used by head_pose.py
        }

        face, landmarks_px, blink = self._get_face_points(frame)
        result["landmarks"] = landmarks_px

        if face:                                    # <-- everything eye-related inside this
            left_eye  = self.LEFT_EYE
            right_eye = self.RIGHT_EYE

            for l in left_eye:
                cv.circle(frame, face[l], 2, (255, 0, 0))
            for r in right_eye:
                cv.circle(frame, face[r], 2, (255, 0, 0))

            leftEAR  = ear(left_eye,  face)
            rightEAR = ear(right_eye, face)
            avgEAR   = (leftEAR + rightEAR) / 2.0

            if not self.calibrated:
                self._calibrate(avgEAR, frame)
            else:
                # ---- blink logic with hysteresis ---------------------------
                if not self.eye_closed and avgEAR < self.close_thresh:
                    self.blink_count += 1           # count once per blink
                    self.eye_closed = True
                    self.start_time = time.time()
                    self.alert_played = False
                elif self.eye_closed and avgEAR > self.open_thresh:
                    self.eye_closed = False         # eyes reopened
                    self.start_time = None
                    self.alert_played = False
                # -------------------------------------------------------------

                if self.eye_closed:
                    elapsed = time.time() - self.start_time
                    result["eyes_closed"] = True
                    result["closed_for"] = elapsed

                    if elapsed > self.warn_after:
                        cv.putText(frame, f"drowsiness: {elapsed:.1f}s", (30, 60),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        result["drowsy"] = True
                        if elapsed >= self.alert_after and not self.alert_played:
                            print(f"Eyes closed for {elapsed:.1f}s! ALERT")
                            self.alert_sound.play()
                            self.alert_played = True
                            result["alert"] = True

            blink_score = None
            if blink and blink["left"] is not None and blink["right"] is not None:
                blink_score = (blink["left"] + blink["right"]) / 2.0

            cv.putText(frame, f"Blink count: {self.blink_count}", (30, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            info = f"EAR: {avgEAR:.3f}"
            if blink_score is not None:
                info += f" | blink score: {blink_score:.2f}"
            cv.putText(frame, info, (30, 120), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            result.update(face_found=True, left_ear=leftEAR, right_ear=rightEAR,
                          avg_ear=avgEAR, blink_score=blink_score,
                          blink_count=self.blink_count,
                          calibrating=not self.calibrated,
                          baseline_ear=self.baseline_ear, close_thresh=self.close_thresh)

        return result

    def close(self):
        self.landmarker.close()
        self.alert_sound.close()

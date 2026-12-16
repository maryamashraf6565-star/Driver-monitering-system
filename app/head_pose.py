"""
head_pose.py
------------
Everything about where the HEAD is pointing:
  - head pose angles (pitch, yaw, roll) from 6 MediaPipe face landmarks + cv.solvePnP
  - personal calibration of the "looking at the road" pose (first few seconds)
  - smoothing of the angles (less jitter)
  - direction label (Forward / Left / Right / Up / Down)
  - "looking away" / "head down" timer and alert sound

It does NOT run MediaPipe itself. drowsiness.py already runs the Face Landmarker, and
returns the landmarks in its result dict (eye_result["landmarks"]). main.py passes them
here, so the model runs only ONCE per frame:

    eye_result  = drowsiness.process(frame)
    pose_result = head_pose.process(frame, eye_result["landmarks"])

It receives a frame + landmarks, draws on the frame, and RETURNS a result dict.
"""

import time
import statistics

import cv2 as cv
import numpy as np

from drowsiness import AlertSound      # reuse the same winsound alert class


# =============================================================================================
# 1) The 6 landmarks and the generic 3D face model
# =============================================================================================
# Idea: we know what an "average" human face looks like in 3D (in millimetres).
# MediaPipe tells us where the same 6 points are in the 2D image.
# solvePnP finds the rotation + translation that, when the 3D face is projected through
# the camera, lands the points on the 2D positions -> that rotation IS the head pose.
#
# MediaPipe Face Mesh landmark ids (same 478-point mesh used for EAR):
POSE_LANDMARKS = [
    1,     # nose tip
    152,   # chin
    33,    # eye corner on the LEFT of the image   (driver's right eye, outer corner)
    263,   # eye corner on the RIGHT of the image  (driver's left eye, outer corner)
    61,    # mouth corner on the LEFT of the image
    291,   # mouth corner on the RIGHT of the image
]

# Generic 3D face model for the same 6 points, same order. Units: mm (approx.).
# Axes are chosen to MATCH OpenCV's camera axes so that a driver looking straight at the
# camera gives rotation = identity = (0, 0, 0) degrees, and nothing flips by 180 deg:
#   x -> to the right of the image, y -> DOWN, z -> away from the camera (into the screen)
# The nose tip is the origin; eyes/mouth/chin are "behind" it, so their z is positive.
MODEL_POINTS_3D = np.array([
    (   0.0,    0.0,    0.0),   # nose tip
    (   0.0,  330.0,   65.0),   # chin              (below the nose -> +y)
    (-225.0, -170.0,  135.0),   # left-image eye    (above the nose -> -y)
    ( 225.0, -170.0,  135.0),   # right-image eye
    (-150.0,  150.0,  125.0),   # left-image mouth corner
    ( 150.0,  150.0,  125.0),   # right-image mouth corner
], dtype=np.float64)

NO_DISTORTION = np.zeros((4, 1))     # we assume the webcam lens has no distortion


# =============================================================================================
# 2) Camera matrix + solvePnP + Euler angles
# =============================================================================================
def camera_matrix(frame_w, frame_h):
    """
    Pinhole camera "intrinsics" K. We do not have a calibrated webcam, so we use the
    standard approximation: focal length ~= image width, optical centre = image centre.
    """
    f = float(frame_w)
    cx, cy = frame_w / 2.0, frame_h / 2.0
    return np.array([[f, 0, cx],
                     [0, f, cy],
                     [0, 0,  1]], dtype=np.float64)


def solve_head_pose(points_2d, frame_w, frame_h, prev_rvec=None, prev_tvec=None):
    """
    points_2d : (6, 2) float array, image pixels of POSE_LANDMARKS (same order as the model)
    Returns (pitch, yaw, roll, rvec, tvec, K) with angles in DEGREES, or None if it failed.

      pitch > 0 : head tilted DOWN  (nodding / looking at the lap)    pitch < 0 : up
      yaw   > 0 : head turned to the DRIVER'S RIGHT (image left, un-mirrored camera)
      roll  > 0 : head tilted clockwise as seen on the screen
    """
    K = camera_matrix(frame_w, frame_h)

    use_guess = prev_rvec is not None and prev_tvec is not None
    ok, rvec, tvec = cv.solvePnP(
        MODEL_POINTS_3D, points_2d, K, NO_DISTORTION,
        rvec=prev_rvec.copy() if use_guess else None,
        tvec=prev_tvec.copy() if use_guess else None,
        useExtrinsicGuess=use_guess,             # start from last frame -> stable, no jumps
        flags=cv.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    R, _ = cv.Rodrigues(rvec)                    # rotation vector (3,) -> rotation matrix (3x3)
    angles = cv.RQDecomp3x3(R)[0]                # R = Rz*Ry*Rx -> angles (deg) about x, y, z
    pitch, yaw, roll = angles[0], angles[1], angles[2]
    return pitch, yaw, roll, rvec, tvec, K


def draw_pose_axes(frame, rvec, tvec, K, length=150.0):
    """Draws the head's own x (red), y (green), z (blue) axes starting at the nose tip."""
    axes_3d = np.array([(0, 0, 0), (length, 0, 0), (0, length, 0), (0, 0, -length)],
                       dtype=np.float64)       # z is drawn toward the camera (out of the face)
    pts, _ = cv.projectPoints(axes_3d, rvec, tvec, K, NO_DISTORTION)
    pts = [tuple(int(v) for v in p.ravel()) for p in pts]
    origin = pts[0]
    cv.line(frame, origin, pts[1], (0, 0, 255), 2)   # x axis  (red)
    cv.line(frame, origin, pts[2], (0, 255, 0), 2)   # y axis  (green)
    cv.line(frame, origin, pts[3], (255, 0, 0), 2)   # z axis  (blue) = where the face points


# =============================================================================================
# 3) The estimator (keeps state between frames)
# =============================================================================================
class HeadPoseEstimator:
    """Keeps the calibration / smoothing / look-away state between frames."""

    def __init__(self,
                 calib_seconds=3.0,
                 yaw_limit=30.0, pitch_down_limit=20.0, pitch_up_limit=20.0,
                 look_away_after=2.0, smoothing=0.5,
                 sound_path=None):
        self.alert_sound = AlertSound(sound_path)

        self.yaw_limit        = yaw_limit         # |yaw| above this = looking left/right
        self.pitch_down_limit = pitch_down_limit  # pitch above this = head down
        self.pitch_up_limit   = pitch_up_limit    # pitch below -this = head up
        self.look_away_after  = look_away_after   # seconds off-road before the alert
        self.smoothing        = smoothing         # 0 = no smoothing, 0.9 = very smooth

        # ---- calibration -----------------------------------------------------
        self.calib_seconds = calib_seconds
        self.calib_values  = []                   # raw (pitch, yaw, roll) during calibration
        self.calib_start   = None
        self.calibrated    = False
        self.neutral_pose  = (0.0, 0.0, 0.0)      # driver's own "straight ahead" pose

        # ---- state variables -------------------------------------------------
        self.smooth_pose = None                   # last smoothed (pitch, yaw, roll)
        self._rvec = None                         # last solvePnP result (used as a guess)
        self._tvec = None
        self.away_start   = None                  # when did the current look-away start?
        self.alert_played = False

    # ------------------------------------------------------------------------
    def _calibrate(self, raw_pose, frame):
        """
        The camera is rarely exactly in front of the driver, so "looking at the road" is not
        (0, 0, 0). Collect the angles for `calib_seconds`; the median becomes the new zero.
        """
        if self.calib_start is None:
            self.calib_start = time.time()
        self.calib_values.append(raw_pose)

        left = self.calib_seconds - (time.time() - self.calib_start)
        cv.putText(frame, f"Calibrating head... look at the road ({max(left, 0):.1f}s)",
                   (30, 150), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        if left <= 0 and len(self.calib_values) >= 10:
            # median ignores short head movements during calibration
            self.neutral_pose = tuple(statistics.median(v[k] for v in self.calib_values)
                                      for k in range(3))
            self.calibrated = True
            print("[HeadPose] neutral pose pitch={:.1f} yaw={:.1f} roll={:.1f}"
                  .format(*self.neutral_pose))

    def _direction(self, pitch, yaw):
        if pitch > self.pitch_down_limit:
            return "Down"
        if pitch < -self.pitch_up_limit:
            return "Up"
        if yaw > self.yaw_limit:
            return "Right"             # driver's right
        if yaw < -self.yaw_limit:
            return "Left"              # driver's left
        return "Forward"

    # ------------------------------------------------------------------------
    def process(self, frame, landmarks):
        """
        frame     : BGR image (drawn on)
        landmarks : eye_result["landmarks"] from drowsiness.py
                    (list of 478 float (x, y) pixel points, or None if no face)
        Returns a result dict.
        """
        result = {
            "face_found":     False,
            "calibrating":    not self.calibrated,
            "pitch":          None,  # degrees, + down / - up       (relative to neutral)
            "yaw":            None,  # degrees, + driver's right / - driver's left
            "roll":           None,  # degrees, + clockwise on screen
            "head_direction": None,  # "Forward", "Left", "Right", "Up", "Down"
            "head_away_for":  0.0,   # seconds the head has not been "Forward"
            "away_score":     None,  # 0 = straight ahead, 0.5 = at the limit, 1 = twice the limit or more
            "distracted":     False, # True once head_away_for > look_away_after
            "head_down":      False, # distracted AND direction == "Down" (nodding off)
            "alert":          False, # True on the frame the sound is played
        }

        if landmarks is None:
            self._rvec = self._tvec = None    # face lost -> next solvePnP starts fresh
            return result

        # 1) pick our 6 points out of the 478 landmarks
        points_2d = np.array([landmarks[i] for i in POSE_LANDMARKS], dtype=np.float64)

        # 2) solvePnP -> raw angles
        h, w = frame.shape[:2]
        out = solve_head_pose(points_2d, w, h, self._rvec, self._tvec)
        if out is None:
            self._rvec = self._tvec = None
            return result
        raw_pitch, raw_yaw, raw_roll, rvec, tvec, K = out
        self._rvec, self._tvec = rvec, tvec
        draw_pose_axes(frame, rvec, tvec, K)
        result["face_found"] = True

        # 3) calibration first
        if not self.calibrated:
            self._calibrate((raw_pitch, raw_yaw, raw_roll), frame)
            result["calibrating"] = not self.calibrated
            return result

        # 4) relative to the driver's own straight-ahead pose
        rel = (raw_pitch - self.neutral_pose[0],
               raw_yaw   - self.neutral_pose[1],
               raw_roll  - self.neutral_pose[2])

        # 5) exponential moving average: new = a*old + (1-a)*current  -> less jitter
        a = self.smoothing
        if self.smooth_pose is None:
            self.smooth_pose = rel
        else:
            self.smooth_pose = tuple(a * o + (1 - a) * c for o, c in zip(self.smooth_pose, rel))
        pitch, yaw, roll = self.smooth_pose

        # 6) direction label
        direction = self._direction(pitch, yaw)

        pitch_limit = self.pitch_down_limit if pitch > 0 else self.pitch_up_limit
        away_score = min(0.5 * max(abs(yaw) / self.yaw_limit, abs(pitch) / pitch_limit), 1.0)

        # 7) timer: how long has the head been away from the road?
        away_for = 0.0
        if direction == "Forward":
            self.away_start = None
            self.alert_played = False
        else:
            if self.away_start is None:
                self.away_start = time.time()
            away_for = time.time() - self.away_start

        distracted = away_for > self.look_away_after
        if distracted:
            msg = "HEAD DOWN" if direction == "Down" else f"LOOKING {direction.upper()}"
            cv.putText(frame, f"{msg}: {away_for:.1f}s", (30, 180),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if not self.alert_played:
                print(f"{msg} for {away_for:.1f}s! ALERT")
                self.alert_sound.play()
                self.alert_played = True
                result["alert"] = True

        # 8) draw the numbers
        cv.putText(frame, f"Pitch: {pitch:+.0f}  Yaw: {yaw:+.0f}  Roll: {roll:+.0f}  [{direction}]",
                   (30, 150), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        result.update(calibrating=False, pitch=pitch, yaw=yaw, roll=roll,
                      head_direction=direction, head_away_for=away_for, away_score=away_score,
                      distracted=distracted, head_down=distracted and direction == "Down")
        return result

    def close(self):
        self.alert_sound.close()

"""
main.py
-------
The conductor. It does not do any detection itself; it only:
  1. creates the camera and the detectors
  2. loops: read frame -> send it to each detector -> show it
  3. cleans up at the end

Run it with:   python app/main.py      (press 'd' to quit)
               python app/main.py --test               (test session T01, T02 ...)
               python app/main.py --driver D2 --location car
               python app/main.py --help                (all options)
The dashboard (R_pipeline/run_dashboard.R) starts this same file with START SESSION and shows the
video in its LIVE tab instead of a window (--no-window). Connection: live_view.py
Session ID, time of day, brightness, seatbelt check, driver condition ... are filled in
AUTOMATICALLY by session_setup.py (nothing to edit here any more).
At start, look at the camera with eyes open for 3 seconds (calibration).

Detectors connected so far:
    drowsiness.py      -> runs MediaPipe once, returns eye results + the face landmarks
    head_pose.py       -> reuses those landmarks to compute pitch / yaw / roll
    object_detector.py -> YOLO26n actions + seatbelt
    hand_tracker.py    -> hands on the wheel + hand-to-mouth rules (eating / drinking)
    driver_identity.py -> learns the driver's face at start, warns if another face drives
    escalation.py      -> drowsy and no response -> "ARE YOU OK?" -> simulated emergency
                          (SPACE = "I am OK"; faster for drivers with a health condition)
"""

import os

from camera import Camera, HumanDetector
from drowsiness import DrowsinessDetector
from head_pose import HeadPoseEstimator
from object_detector import ObjectDetector
from driver_identity import DriverIdentity
from hand_tracker import HandTracker

from state_classifier import StateClassifier
from logger import SessionLogger
import cv2 as cv
from escalation import EscalationManager, SPACE
import session_setup

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # app/ folder, wherever you run from


def main():
    # ---- session settings: automatic / remembered / command line (session_setup.py) ----
    S = session_setup.setup()
    brightness = session_setup.BrightnessMeter(n_frames=90)    # ~first 3 s of the session

    camera     = Camera(index=S.source, window_name="Video", quit_key="d", width=640, height=480)
    human      = HumanDetector(every_n=5)          # YuNet every 5th frame
    drowsiness = DrowsinessDetector(
        warn_after=1.5, alert_after=2.0,           # same timings as before
        calib_seconds=3.0,                         # personal calibration time
        close_ratio=0.75, open_ratio=0.85,         # hysteresis thresholds
    )
    head_pose  = HeadPoseEstimator(
        calib_seconds=3.0,                         # same calibration time as the eyes
        yaw_limit=30.0,                            # |yaw| > 30 deg  -> looking left/right
        pitch_down_limit=20.0, pitch_up_limit=20.0,
        look_away_after=2.0,                       # seconds away before the alert
        smoothing=0.5,
    )
    objects    = ObjectDetector(
        conf=0.5,                                  # min confidence for a box
        imgsz=640,                                 # same size as training
        every_n=2,                                 # YOLO at most every 2nd frame (in the background)
        warn_after=1.0,                            # warn when a behavior lasts 1 s
        check_seatbelt=S.check_seatbelt,           # automatic: on in the car, off at a desk
        seatbelt_warn_after=5.0,                   # "NO SEATBELT" after 5 s without a belt
    )
    
    identity   = DriverIdentity(
        enroll_seconds=4.0,                        # learns the driver's face during the first 4 s
        change_after=2.0,                          # another face drives for 2 s -> "NEW FACE" + sound
        confirm_window=20.0,                       # Driver 1 has 20 s to confirm (show both faces)
        faces_dir=os.path.join(SCRIPT_DIR, "faces_images"),   # stored faces, one folder per person:
                                                   # known face -> not saved again, new face -> saved
        expected=S.driver_id,                      # who logged in -> "FACE DOES NOT MATCH LOGIN" if not
        nicknames=session_setup.driver_names(),    # D1 -> name on the screen
    )

    hands      = HandTracker(
        check_wheel=S.check_seatbelt,              # car = on, desk = off (same as the seatbelt)
        off_warn_after=2.0,                        # no hand on the wheel for 2 s -> warning
        mouth_dist=0.25,                           # hand this close to the mouth = contact
        every_n=2,                                 # at most every 2nd frame (in the background)
        zone_file=session_setup.wheel_zone_file(S.source),   # wheel area of this camera
    )

    states = StateClassifier(check_seatbelt=S.check_seatbelt)
    escalate = EscalationManager(driver_condition=S.condition)
    log      = SessionLogger(S.session_id, S.driver_id, lighting=S.time_of_day, location=S.location,
                             camera=S.camera, condition=S.condition, notes=S.notes)
    key = None                     # last key pressed (SPACE answers the escalation)
    try:
        while True:
            isTrue, frame = camera.read()
            if not isTrue:
                break
            clean = frame.copy()   # untouched camera image for YOLO (no axes/boxes drawn on it)
            brightness.add(clean)  # scene brightness, measured during the first seconds

            # 1) blue "Human" box (YuNet)
            human.detect_and_draw(frame)

            # 2) eyes: EAR, blinks, drowsiness
            eye_result = drowsiness.process(frame)
            # eye_result is a dict, e.g. eye_result["avg_ear"], eye_result["drowsy"]
            # -> later: pass it to state_classifier.py and logger.py

            # 2b) head pose: reuses the landmarks drowsiness.py already found
            pose_result = head_pose.process(frame, eye_result["landmarks"])
            # pose_result is a dict, e.g. pose_result["yaw"], pose_result["distracted"]

            # 3) actions + seatbelt: drinking, eating, phone, smoking, seatbelt (your 5-class YOLO26n)
            obj_result = objects.process(frame, clean, eye_result["landmarks"])
            # 3b) who is driving? (face recognition on the clean image)
            id_result = identity.process(frame, clean)
            # id_result["status"]: enrolling / verified / pending / unauthorized

            # 3c) hands: on the wheel? hand-to-mouth -> eating / drinking rules
            hand_result = hands.process(frame, clean, eye_result["landmarks"], obj_result)
            # hand_result["wheel_status"]: Both / One / Off / Unchecked (no hands seen yet)
            # hand_result["mouth_event"]: dict when a hand-to-mouth event is decided

            state_result = states.process(frame, eye_result, pose_result, obj_result, hand_result)

            # 3d) health escalation: drowsy and no reaction -> level 2 -> level 3 (simulated)
            esc_result = escalate.process(frame, state_result, eye_result, key)
            # esc_result["level"]: 0-3; esc_result["episode"]: dict when an episode ends

            log.log(state_result, eye_result, pose_result, id_result, esc_result)
            # obj_result is a dict, e.g. obj_result["behavior"], obj_result["confidence"]
            # -> later: pass eye_result + obj_result to state_classifier.py

            # 4) FPS in the corner (aim for 25+)
            camera.draw_fps(frame)

            S.live.publish(frame)                  # the video in the dashboard (LIVE tab)
            key = None
            if not S.no_window:
                camera.show(frame)
                # read the keyboard ONCE per frame (a 2nd waitKey would swallow the SPACE press)
                key = cv.waitKey(1) & 0xFF
            if S.live.take("ok"):                  # "I AM OK" in the dashboard = SPACE
                key = SPACE
            if key == ord(camera.quit_key):
                break
            if key == ord("w") or S.live.take("wheel"):    # learn the wheel area again
                hands.recalibrate()
            if S.live.take("stop"):                # STOP SESSION in the dashboard -> end cleanly
                break
    finally:
        camera.print_fps()
        objects.close()
        drowsiness.close()
        head_pose.close()
        identity.close()
        hands.close()
        escalate.close()
        log.close()
        session_setup.finish(S, brightness, log)        # session_meta.csv row + status "finished"
        camera.release()


if __name__ == "__main__":
    main()

"""
camera.py
---------
Everything about the webcam and the screen:
  - opening the webcam and reading frames
  - showing a frame in a window + FPS counter
  - checking the quit key
  - closing the camera and windows
It also holds the YuNet "Human" face box, because it works on the raw frame
before any drowsiness logic runs.

This file knows NOTHING about EAR or drowsiness.
"""

import os
import sys
import time
import cv2 as cv


class Camera:
    """Opens the webcam and gives frames to main.py one by one."""

    def __init__(self, index=0, window_name="Video", quit_key="d", width=640, height=480):
        """index: webcam number (0, 1 ...) or the address of a phone / IP camera / video file."""
        if str(index).isdigit():
            index = int(index)
        # CAP_DSHOW opens the webcam faster and more reliably on Windows
        if sys.platform.startswith("win") and isinstance(index, int):
            self.capture_frames = cv.VideoCapture(index, cv.CAP_DSHOW)
        else:
            self.capture_frames = cv.VideoCapture(index)
        if not self.capture_frames.isOpened():
            raise SystemExit(f"Camera '{index}' cannot be opened (not connected, or used by another program)")

        # a smaller frame = faster processing = higher FPS
        self.capture_frames.set(cv.CAP_PROP_FRAME_WIDTH, width)
        self.capture_frames.set(cv.CAP_PROP_FRAME_HEIGHT, height)

        self.window_name = window_name
        self.quit_key = quit_key

        self._t_prev = time.time()
        self.fps = 0.0
        self._t_start, self._frames, self._waited = None, 0, 0.0     # for the summary at the end

    def read(self):
        """Returns (isTrue, frame) exactly like cv.VideoCapture.read()."""
        t = time.time()
        isTrue, frame = self.capture_frames.read()
        if self._t_start is None:
            self._t_start = time.time()                # the first frame: start counting
        else:
            self._waited += time.time() - t
            self._frames += 1
        return isTrue, frame

    def draw_fps(self, frame):
        """Measures FPS (smoothed) and writes it in the top-right corner."""
        now = time.time()
        dt = now - self._t_prev
        self._t_prev = now
        if dt > 0:
            current = 1.0 / dt
            self.fps = current if self.fps == 0 else 0.9 * self.fps + 0.1 * current
        w = frame.shape[1]
        cv.putText(frame, f"FPS: {self.fps:.0f}", (w - 130, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return self.fps

    def show(self, frame):
        cv.imshow(self.window_name, frame)

    def should_quit(self):
        """True when the quit key is pressed (default 'd', same as before)."""
        return cv.waitKey(1) & 0xFF == ord(self.quit_key)

    def print_fps(self):
        """Average speed of the session. A long camera wait = the webcam itself is the limit
        (many webcams slow down in the dark), not the program."""
        if self._frames:
            seconds = time.time() - self._t_start
            print(f"[Camera] average {self._frames / seconds:.1f} FPS, "
                  f"waited {1000 * self._waited / self._frames:.0f} ms per frame for the webcam")

    def release(self):
        self.capture_frames.release()
        cv.destroyAllWindows()


class HumanDetector:
    """
    YuNet face detector that draws the blue 'Human' box.
    It now runs only every `every_n` frames (Face Mesh already tracks the face),
    and re-draws the last boxes in between so they do not flicker.
    """

    def __init__(self, model_path=None, every_n=5):
        if model_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, "..", "models", "face_detection_yunet_2026may.onnx")

        self.face_detector = cv.FaceDetectorYN.create(
            model=model_path, config="", input_size=(320, 320),
            score_threshold=0.5, nms_threshold=0.3, top_k=5000,
        )
        self.every_n = max(1, every_n)
        self._frame_i = 0
        self._last_faces = None

    def detect_and_draw(self, frame):
        """Detects faces (every N frames), draws the boxes, and returns the faces."""
        if self._frame_i % self.every_n == 0:
            h, w = frame.shape[:2]
            self.face_detector.setInputSize((w, h))
            _, self._last_faces = self.face_detector.detect(frame)
        self._frame_i += 1

        faces = self._last_faces
        if faces is not None:
            for f in faces:
                x, y, l, k = f[0:4].astype(int)
                cv.rectangle(frame, (x, y), (x + l, y + k), (255, 0, 0), 2)
                cv.putText(frame, "Human", (x, y), cv.FONT_HERSHEY_COMPLEX, 1.0, (255, 0, 0), 2)

        return faces

"""
live_view.py
------------
Connects ONE running session to the Shiny dashboard. Every session has its own files, so several
sessions (one camera each) can run at the same time:

    <LIVE_DIR>/S12.json    who is running: session, driver, camera, process id
    <LIVE_DIR>/S12.jpg     the newest frame, with everything drawn on it (the LIVE tab shows it)
    <LIVE_DIR>/S12.stop    the dashboard asks: end the session cleanly
    <LIVE_DIR>/S12.ok      ... the driver answered "I am OK"   (same as SPACE in the window)
    <LIVE_DIR>/S12.wheel   ... learn the wheel area again      (same as 'w' in the window)

All of them are deleted when the session ends: no picture of the driver is kept.
LIVE_DIR is C:/Users/<you>/AppData/Local/dms_live and not data/, because data/ is inside OneDrive,
which would upload every frame.
R_pipeline/GUI/drive.R reads the same folder.
"""

import os
import glob
import json
import time
import atexit

import cv2 as cv


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.join(SCRIPT_DIR, "..", "data"),
                        "dms_live")


def claim(session_id):
    """Reserves a Session_ID. False if another session that is starting right now has it already."""
    os.makedirs(LIVE_DIR, exist_ok=True)
    try:
        open(os.path.join(LIVE_DIR, f"{session_id}.json"), "x").close()
        return True
    except FileExistsError:
        return False


class LiveView:
    def __init__(self, session_id, info, fps=8, quality=70):
        os.makedirs(LIVE_DIR, exist_ok=True)
        self.session_id = session_id
        self.every = 1.0 / fps                     # the dashboard does not need every frame
        self.quality = [cv.IMWRITE_JPEG_QUALITY, quality]
        self._next = 0.0
        for command in ("stop", "ok", "wheel"):    # left over from a crashed session
            self.take(command)
        self._write("json", json.dumps(info, indent=1).encode("utf-8"))
        atexit.register(self.close)                # also when the program ends with an error

    def _path(self, ext):
        return os.path.join(LIVE_DIR, f"{self.session_id}.{ext}")

    def _write(self, ext, data):
        """Write next to it, then swap: the dashboard never reads half a file."""
        tmp = self._path(ext + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, self._path(ext))

    def publish(self, frame):
        """Call once per frame; saves about `fps` pictures per second."""
        now = time.monotonic()
        if now < self._next:
            return
        self._next = now + self.every
        ok, jpg = cv.imencode(".jpg", frame, self.quality)
        if ok:
            try:
                self._write("jpg", jpg.tobytes())
            except OSError:
                pass                               # the dashboard is reading it: skip this one

    def take(self, command):
        """True (once) when the dashboard sent this command."""
        try:
            os.remove(self._path(command))
            return True
        except OSError:
            return False

    def close(self):
        for path in glob.glob(self._path("*")):
            try:
                os.remove(path)
            except OSError:
                pass

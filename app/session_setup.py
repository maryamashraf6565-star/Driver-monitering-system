"""
session_setup.py
----------------
Fills in the session settings AUTOMATICALLY, so nothing has to be edited in main.py:

  automatic   : Session_ID (next free S01, S02 ...; tests T01, T02 ...), date/time, time of day,
                camera brightness (measured during the first seconds), seatbelt check (car = on)
  remembered  : the driver list in data/drivers.csv (ID, nickname, condition, glasses) and the
                last used driver / location / camera in data/last_session.json
  optional    : anything can still be overridden on the command line (this is what the Shiny
                GUI will use):

    python app/main.py                                  # everything automatic / remembered
    python app/main.py --test                           # a test session  -> T01, T02 ...
    python app/main.py --driver D2 --location car
    python app/main.py --new-driver "Omar" --condition diabetes --glasses yes
    python app/main.py --seatbelt off --notes "rain"

For the GUI:
  --no-window               : no video window, the dashboard shows the video (LIVE tab)
  --source 1                : which camera (number, or address of a phone / IP camera)
  S.live                    : status, newest frame and commands of this session (live_view.py)
  data/session_meta.csv     : one row per session with all these settings + brightness
                              (join it with session_info.csv by Session_ID in R)
"""

import os
import re
import csv
import json
import glob
import argparse
import datetime

import cv2 as cv
import numpy as np

from live_view import LiveView, claim
from logger import SESSION_COLS, upgrade_csv


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))

CONDITIONS = ["none", "diabetes", "heart", "epilepsy"]
DRIVER_COLS = ["Driver_ID", "Nickname", "Condition", "Glasses", "Created"]
META_COLS = ["Session_ID", "Driver_ID", "Nickname", "Condition", "Glasses", "Location", "Camera",
             "Seatbelt_Check", "Date", "Start", "End", "Time_of_Day", "Brightness_Mean",
             "Brightness_Label", "Test_Session", "Notes"] + SESSION_COLS


# =============================================================================================
# small helpers
# =============================================================================================
def _paths(data_dir):
    return {
        "raw":      os.path.join(data_dir, "raw"),
        "drivers":  os.path.join(data_dir, "drivers.csv"),
        "last":     os.path.join(data_dir, "last_session.json"),
        "meta":     os.path.join(data_dir, "session_meta.csv"),
    }


def next_session_id(raw_dir, prefix="S"):
    """Next free number, from the files that really exist (a crashed session still counts)."""
    nums = []
    for f in glob.glob(os.path.join(raw_dir, f"{prefix}*_*")):
        m = re.match(rf"^{prefix}(\d+)_", os.path.basename(f))
        if m:
            nums.append(int(m.group(1)))
    return f"{prefix}{(max(nums) + 1) if nums else 1:02d}"


def wheel_zone_file(source, data_dir=None):
    """Every camera sees the wheel somewhere else -> its own saved area (camera 0: as before)."""
    tag = "" if str(source) == "0" else "_" + re.sub(r"[^A-Za-z0-9]+", "_", str(source)).strip("_")
    return os.path.join(data_dir or DATA_DIR, f"wheel_zone{tag}.json")


def time_of_day(dt):
    h = dt.hour
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 20:
        return "evening"
    return "night"


def _read_drivers(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def driver_names(data_dir=None):
    """{"D1": "Omar", ...} from drivers.csv (names shown on the screen)."""
    return {d["Driver_ID"]: d["Nickname"] for d in _read_drivers(_paths(data_dir or DATA_DIR)["drivers"])
            if d.get("Nickname")}


def _write_drivers(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DRIVER_COLS)
        w.writeheader()
        w.writerows(rows)


def _yes_no(v):
    return "yes" if str(v).strip().lower() in ("yes", "y", "true", "1") else "no"


# =============================================================================================
# brightness of the scene (measured, not typed)
# =============================================================================================
class BrightnessMeter:
    """Average grey level (0 = black, 255 = white) of the first `seconds_frames` frames."""

    def __init__(self, n_frames=90):
        self.n_frames = n_frames
        self.values = []

    def add(self, frame):
        if len(self.values) < self.n_frames:
            self.values.append(float(np.mean(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))))

    @property
    def mean(self):
        return round(float(np.mean(self.values)), 1) if self.values else None

    @property
    def label(self):
        m = self.mean
        if m is None:
            return ""
        return "bright" if m >= 110 else "dim" if m >= 60 else "dark"


# =============================================================================================
# the settings
# =============================================================================================
class Settings:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return "\n".join(f"  {k:15s}: {v}" for k, v in self.__dict__.items() if not k.startswith("_"))


def setup(argv=None, data_dir=None):
    """Reads the command line, fills in everything else, prints a summary, returns Settings."""
    p = argparse.ArgumentParser(description="Driver Monitoring System - one session")
    p.add_argument("--session", help="force a Session_ID (default: next free S01, S02 ...)")
    p.add_argument("--test", action="store_true", help="test session -> T01, T02 ... (kept apart)")
    p.add_argument("--driver", help="existing Driver_ID, e.g. D2 (default: last used)")
    p.add_argument("--new-driver", metavar="NICKNAME", help="add a new driver -> gets the next ID")
    p.add_argument("--condition", choices=CONDITIONS, help="health profile (default: the driver's)")
    p.add_argument("--glasses", choices=["yes", "no"], help="(default: the driver's)")
    p.add_argument("--location", choices=["car", "desk"], help="(default: last used, else car)")
    p.add_argument("--camera", help="camera position, e.g. dashboard (default: last used)")
    p.add_argument("--source", default="0",
                   help="webcam number, or address of a phone / IP camera (default: 0)")
    p.add_argument("--no-window", action="store_true", help="no video window (started by the GUI)")
    p.add_argument("--seatbelt", choices=["auto", "on", "off"], default="auto",
                   help="auto = on in the car, off at a desk")
    p.add_argument("--notes", default="", help="free text, e.g. 'rain', 'passenger talking'")
    a = p.parse_args(argv)

    P = _paths(data_dir or DATA_DIR)
    os.makedirs(P["raw"], exist_ok=True)
    last = json.load(open(P["last"])) if os.path.exists(P["last"]) else {}

    # ---- driver: new / given / last used / first ever ---------------------------------
    drivers = _read_drivers(P["drivers"])
    if a.new_driver:
        # removed drivers count too: somebody new must not get their ID and their sessions
        faces = os.path.join(SCRIPT_DIR, "faces_images")
        used = ([d["Driver_ID"] for d in drivers]
                + [s.get("Driver_ID") or "" for s in _read_drivers(os.path.join(os.path.dirname(P["raw"]), "session_info.csv"))]
                + (os.listdir(faces) if os.path.isdir(faces) else []))
        nums = [int(i[1:]) for i in used if re.fullmatch(r"D\d+", i)]
        d = {"Driver_ID": f"D{(max(nums) + 1) if nums else 1}", "Nickname": a.new_driver,
             "Condition": a.condition or "none", "Glasses": _yes_no(a.glasses or "no"),
             "Created": datetime.date.today().isoformat()}
        drivers.append(d)
        _write_drivers(P["drivers"], drivers)
        print(f"[Setup] New driver added: {d['Driver_ID']} ({d['Nickname']})")
    else:
        wanted = a.driver or last.get("driver") or "D1"
        d = next((x for x in drivers if x["Driver_ID"] == wanted), None)
        if d is None:
            if a.driver and drivers:
                raise SystemExit(f"Driver '{a.driver}' not found in {P['drivers']}. "
                                 f"Known: {[x['Driver_ID'] for x in drivers]}  (or use --new-driver NAME)")
            d = {"Driver_ID": wanted, "Nickname": "", "Condition": "none", "Glasses": "no",
                 "Created": datetime.date.today().isoformat()}
            drivers.append(d)
            _write_drivers(P["drivers"], drivers)
            print(f"[Setup] Driver {wanted} registered (edit {P['drivers']} to add a nickname / condition)")

    condition = a.condition or d.get("Condition") or "none"
    glasses = a.glasses or d.get("Glasses") or "no"

    # ---- session id, place, seatbelt ------------------------------------------------------
    prefix = "T" if a.test else "S"
    session_id = a.session or next_session_id(P["raw"], prefix)
    while not a.session and not claim(session_id):     # another session is starting with this ID
        session_id = f"{prefix}{int(session_id[1:]) + 1:02d}"
    if a.session and glob.glob(os.path.join(P["raw"], f"{a.session}_*")):
        raise SystemExit(f"Session '{a.session}' already has files in {P['raw']}. Choose another id.")

    location = a.location or last.get("location") or "car"
    camera = a.camera or last.get("camera") or "dashboard"
    check_seatbelt = {"on": True, "off": False}.get(a.seatbelt, location == "car")

    now = datetime.datetime.now()
    S = Settings(session_id=session_id, driver_id=d["Driver_ID"], nickname=d.get("Nickname", ""),
                 condition=condition, glasses=glasses, location=location, camera=camera,
                 check_seatbelt=check_seatbelt, time_of_day=time_of_day(now), test=a.test,
                 notes=a.notes, start=now, source=a.source, no_window=a.no_window, _paths=P)

    # remember for next time
    json.dump({"driver": S.driver_id, "location": location, "camera": camera},
              open(P["last"], "w"), indent=1)

    print("[Setup] Session settings:\n" + repr(S))
    S.live = LiveView(S.session_id, {
        "session_id": S.session_id, "driver_id": S.driver_id, "nickname": S.nickname,
        "location": S.location, "source": S.source,
        "started": S.start.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()})
    return S


# =============================================================================================
# end of the session: session_meta.csv
# =============================================================================================
def finish(S, brightness=None, log=None):
    """Call in main.py's `finally`: writes the session_meta.csv row and takes the session off the GUI.
    log: the SessionLogger (gives the SESSION_COLS: start, end, length, alerts)."""
    end = datetime.datetime.now()
    path = S._paths["meta"]
    upgrade_csv(path, META_COLS)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(META_COLS)
        w.writerow([S.session_id, S.driver_id, S.nickname, S.condition, S.glasses, S.location,
                    S.camera, "on" if S.check_seatbelt else "off", S.start.strftime("%Y-%m-%d"),
                    S.start.strftime("%H:%M:%S"), end.strftime("%H:%M:%S"), S.time_of_day,
                    brightness.mean if brightness else "", brightness.label if brightness else "",
                    "yes" if S.test else "no", S.notes]
                   + (log.session_cells() if log else [""] * len(SESSION_COLS)))
    S.live.close()
    print(f"[Setup] Session {S.session_id} finished; settings saved to {path}")

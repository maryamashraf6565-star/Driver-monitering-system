"""
logger.py
---------
Writes what happened in a session to TWO CSV files (in project/data/raw/) for the R analysis.

1) <Session>_samples.csv  ONE ROW PER SECOND: what was the driver doing at this second?
   Session_ID, Driver_ID, Date, Session_Start, Time_s, State, Confidence, State_Source, Alert,
   Alert_Triggered, EAR, Pitch, Yaw, Roll, Head_Pose, Blink_Count, Seatbelt, Wheel_Status,
   Hand_At_Mouth, Identity, Escalation_Level
   - Confidence       : 0-1, its meaning depends on State_Source (do not compare different sources):
                        yolo          model confidence (Using Phone, Eating, Drinking, Smoking)
                        hand_rules    YOLO box near the mouth, or strength of the chewing motion
                        ear           Drowsy:     0.5 = eyes at the closed limit, 1 = fully past it
                        head_pose     Distracted: 0.5 = head at the limit, 1 = twice the limit
                        ear+head_pose Normal: 1 = eyes open and head straight, < 0.5 = a blink / glance
                        Empty while calibrating (first ~3 s) and for No Face (nothing to measure).
   - Alert            : ON / OFF, a state or hands-off warning is showing at this moment
   - Alert_Triggered  : TRUE only in the row where a NEW warning started (also seatbelt, wheel,
                        identity) -> sum() = number of warnings
   - Seatbelt         : On / Off / Unchecked, as seen at this moment (not smoothed)
   - Wheel_Status     : Both / One / Off / Unchecked (Unchecked = desk, or hands not visible)
   - Identity         : enrolling / verified / pending / unauthorized   (driver_identity.py)
   - Escalation_Level : 0-3 from escalation.py (0 = nothing, 3 = simulated emergency)

2) <Session>_events.csv   ONE ROW PER STATE THAT APPEARED: when did it start, how long did it last?
   Session_ID, Driver_ID, Date, Session_Start, Timestamp, Session_Time_s, Behavior, Duration_s,
   Alert_Triggered
   - Timestamp / Session_Time_s : the start of the state (clock time / seconds from Session_Start)
   - Duration_s of a "Drowsy" row = the driver's reaction time (warning -> eyes open again)
   - Main states (never overlap, they add up to Session_Length_s -> use for "% of time"):
       Normal, Drowsy, Distracted, Using Phone, Eating, Drinking, Smoking, No Face
   - Parallel rows (happen at the SAME time as a main state -> leave them out of "% of time"):
       No Seatbelt, Hands Off Wheel, Unknown Driver, Unauthorized Driver, Login Mismatch (the face is
       not the driver who logged in, lasts until the end of the session), and the 0-second marks
       Driver Change Confirmed, Driver Back
     No Seatbelt / Hands Off Wheel are only logged if they last 5 s / 2 s (confirmation), but then
     they start at the REAL beginning, not at the moment of the warning.
   - Alert_Triggered  : TRUE if the driver was warned during this event. When does a warning start?
       Drowsy        eyes closed 1.5 s (sound at 2 s)     Eating        after 10 s (minor)
       Distracted    head away 2 s (+ sound)              No Face       after 3 s
       Phone, Drinking, Smoking   after 1 s               No Seatbelt   after 5 s
       Hands Off Wheel            after 2 s               Normal        never
     (An Eating event can be TRUE earlier if the head is also turned away or the eyes are closed.)
   - Rows are written when a state ENDS, so sort by Session_Time_s in R.

In both files:
   - Driver_ID     : the same IDs as data/drivers.csv (D1, D2 ...). Guest_1, Guest_2 = another person
                     who took over and was confirmed; Unknown = a face that is not confirmed
                     or does not match the login.
                     An event belongs to the driver at its start.
   - Date, Session_Start : YYYY-MM-DD and YYYY-MM-DD HH:MM:SS (Session_Start + Time_s = clock time)

Plus one summary row per session in data/session_info.csv and data/session_meta.csv, with
Session_Start, Session_End, Session_Length_s (first to last frame = the denominator for "% of time")
and Alert_Triggered (any warning at all). Join them by Session_ID.

Rows are flushed immediately, so a crash loses almost nothing.
"""

import os
import csv
import time
import datetime
import statistics


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "data"))

SAMPLE_COLS = ["Session_ID", "Driver_ID", "Date", "Session_Start", "Time_s", "State", "Confidence",
               "State_Source", "Alert", "Alert_Triggered", "EAR", "Pitch", "Yaw", "Roll", "Head_Pose",
               "Blink_Count", "Seatbelt", "Wheel_Status", "Hand_At_Mouth", "Identity",
               "Escalation_Level"]
EVENT_COLS = ["Session_ID", "Driver_ID", "Date", "Session_Start", "Timestamp", "Session_Time_s",
              "Behavior", "Duration_s", "Alert_Triggered"]
SESSION_COLS = ["Session_Start", "Session_End", "Session_Length_s", "Alert_Triggered"]   # see session_cells()
INFO_COLS = ["Session_ID", "Driver_ID", "Date", "Start", "End", "Duration_min", "Lighting",
             "Location", "Camera", "Notes", "Events", "Blink_Count", "Blinks_per_min",
             "Baseline_EAR", "Close_Thresh", "Condition", "Driver_Changes", "Escalations",
             "Emergencies", "Mean_Reaction_s"] + SESSION_COLS


def _r(x, n=3):
    return "" if x is None else round(float(x), n)


def _bool(x):
    return "TRUE" if x else "FALSE"                # read_csv() in R turns this into a logical


def upgrade_csv(path, cols):
    """An older file with other columns -> rewrite it with the new header (old rows keep their
    values; Session_Start is filled from Date + Start, the other new columns stay empty)."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    if header == cols:
        return
    for r in rows:
        if not r.get("Session_Start") and r.get("Date") and r.get("Start"):
            r["Session_Start"] = f"{r['Date']} {r['Start']}"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[Logger] {path} upgraded to the new columns")


class SessionLogger:
    def __init__(self, session_id, driver_id="", lighting="", location="", camera="", notes="",
                 out_dir=None, sample_every=1.0, condition="none"):
        self.session_id, self.driver_id = session_id, driver_id
        self.meta = dict(Lighting=lighting, Location=location, Camera=camera, Notes=notes)
        self.condition = condition
        self.raw_dir = out_dir or os.path.join(DATA_DIR, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)

        ev_path = os.path.join(self.raw_dir, f"{session_id}_events.csv")
        sm_path = os.path.join(self.raw_dir, f"{session_id}_samples.csv")
        if os.path.exists(ev_path):
            raise FileExistsError(f"{ev_path} already exists. Use a new SESSION_ID (e.g. S02).")

        self._ev_file = open(ev_path, "w", newline="", encoding="utf-8")
        self._sm_file = open(sm_path, "w", newline="", encoding="utf-8")
        self._ev = csv.writer(self._ev_file); self._ev.writerow(EVENT_COLS)
        self._sm = csv.writer(self._sm_file); self._sm.writerow(SAMPLE_COLS)

        self.start_mono = time.monotonic()
        self.start_wall = datetime.datetime.now()
        self.date = self.start_wall.strftime("%Y-%m-%d")
        self.session_start = self.start_wall.strftime("%Y-%m-%d %H:%M:%S")
        self.sample_every = sample_every
        self._next_sample = None
        self._first_t = self._last_t = None        # first and last frame

        self.event_id = 0
        self._open = {}                # states going on now: slot -> dict (see _track)
        self._new_warning = False      # did a warning START since the last sample row?
        self.alert_triggered = False   # any warning in the whole session?
        self.blink_count = 0
        self.baseline_ear = None
        self.close_thresh = None
        self.driver_changes = 0
        self.reactions, self.emergencies = [], 0
        print(f"[Logger] Session {session_id} -> {ev_path}")

    # ------------------------------------------------------------------------
    def _now(self):
        t = time.monotonic() - self.start_mono
        return t, self.start_wall + datetime.timedelta(seconds=t)

    def _driver(self, identity):
        """Who drives now, as an ID of drivers.csv. driver_identity.py calls the person who started
        "Driver 1" = this session's driver; "Driver 2" ... = somebody who took over."""
        if identity.get("status") in ("pending", "unauthorized"):
            return "Unknown"
        n = int((identity.get("driver") or "Driver 1").split()[-1])
        if n == 1 and identity.get("login_match") is False:
            return "Unknown"                   # somebody else used this driver's login
        return self.driver_id if n == 1 else f"Guest_{n - 1}"

    def _write_event(self, behavior, driver, t0, t_end, warned):
        self.event_id += 1
        wall0 = self.start_wall + datetime.timedelta(seconds=t0)
        self._ev.writerow([self.session_id, driver, self.date, self.session_start,
                           wall0.strftime("%Y-%m-%d %H:%M:%S"), _r(t0, 2), behavior,
                           _r(t_end - t0, 2), _bool(warned)])
        self._ev_file.flush()

    def _track(self, slot, behavior, t, driver="", warned=True, since=0.0):
        """One slot = one thing that can be going on (state / belt / wheel / identity).
        When its behavior changes, the old one is written and the new one starts.
        warned: is the driver being warned about it right now?
        since : it really started this many seconds ago (it had to be confirmed first)."""
        old = self._open.get(slot)
        if old and old["behavior"] != behavior:
            self._write_event(old["behavior"], old["driver"], old["t0"], t, old["warned"])
            old = None
        if behavior and not old:
            old = dict(behavior=behavior, driver=driver, t0=max(t - since, self._first_t), warned=False)
        self._open[slot] = old
        if old and warned and not old["warned"]:
            old["warned"] = self._new_warning = self.alert_triggered = True

    # ------------------------------------------------------------------------
    def log(self, state_result, eye=None, pose=None, identity=None, escalation=None):
        """Call once per frame with the state classifier's result (+ eye / pose / identity /
        escalation dicts)."""
        eye, pose, identity, escalation = eye or {}, pose or {}, identity or {}, escalation or {}
        t, _ = self._now()
        if self._first_t is None:
            self._first_t = t
            self._next_sample = t // self.sample_every + 1     # rows at the whole seconds
        self._last_t = t
        state = state_result["state"]
        driver = self._driver(identity)
        id_status = identity.get("status", "")

        self.blink_count = eye.get("blink_count", self.blink_count) or self.blink_count
        if eye.get("baseline_ear") is not None:
            self.baseline_ear = eye["baseline_ear"]
        if eye.get("close_thresh") is not None:
            self.close_thresh = eye["close_thresh"]
        self.driver_changes = identity.get("driver_changes", self.driver_changes)
        ep = escalation.get("episode")                 # only for the summary in session_info.csv
        if ep:
            self.reactions.append(ep["reaction_time_s"])
            self.emergencies += bool(ep["emergency"])

        # ---- events: the main state + the things that run in parallel with it --------
        self._track("state", state, t, driver,
                    warned=state_result.get("state_alert") or escalation.get("level", 0) >= 2)
        self._track("belt", "No Seatbelt" if state_result.get("seatbelt_warning") else None, t, driver,
                    since=state_result.get("no_seatbelt_for", 0.0))
        self._track("wheel", "Hands Off Wheel" if state_result.get("wheel_warning") else None, t, driver,
                    since=state_result.get("hands_off_for", 0.0))
        self._track("identity", {"pending": "Unknown Driver",
                                 "unauthorized": "Unauthorized Driver"}.get(id_status), t, driver)
        self._track("login", "Login Mismatch" if identity.get("login_match") is False else None, t, driver)
        if identity.get("event") in ("Driver Change Confirmed", "Driver Back"):
            self._write_event(identity["event"], driver, t, t, False)     # 0-second mark

        # ---- one sample per second -------------------------------------------------
        if t >= self._next_sample:
            # next whole second (not t + 1 s, which would slowly drift and skip seconds)
            self._next_sample = (t // self.sample_every + 1) * self.sample_every
            self._sm.writerow([
                self.session_id, driver, self.date, self.session_start, _r(t, 2), state,
                _r(state_result.get("confidence")), state_result.get("state_source") or "",
                "ON" if state_result.get("alert") else "OFF", _bool(self._new_warning),
                _r(state_result.get("ear")),
                _r(pose.get("pitch"), 1), _r(pose.get("yaw"), 1), _r(pose.get("roll"), 1),
                pose.get("head_direction") or "", self.blink_count,
                state_result.get("seatbelt_status", ""), state_result.get("wheel_status", ""),
                "YES" if state_result.get("hand_at_mouth") else "NO",
                id_status, escalation.get("level", ""),
            ])
            self._new_warning = False
            self._sm_file.flush()

    def session_cells(self):
        """The common columns of one whole session (session_info.csv and session_meta.csv)."""
        first, last = self._first_t or 0.0, self._last_t or 0.0
        end = self.start_wall + datetime.timedelta(seconds=last)
        return [self.session_start, end.strftime("%Y-%m-%d %H:%M:%S"), _r(last - first, 2),
                _bool(self.alert_triggered)]

    # ------------------------------------------------------------------------
    def close(self):
        t, wall = self._now()
        for slot in list(self._open):
            self._track(slot, None, self._last_t)      # write everything still going on
        self._ev_file.close(); self._sm_file.close()

        minutes = t / 60.0
        info_path = os.path.join(DATA_DIR, "session_info.csv")
        upgrade_csv(info_path, INFO_COLS)
        new = not os.path.exists(info_path)
        with open(info_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(INFO_COLS)
            w.writerow([self.session_id, self.driver_id, self.start_wall.strftime("%Y-%m-%d"),
                        self.start_wall.strftime("%H:%M:%S"), wall.strftime("%H:%M:%S"), _r(minutes, 2),
                        self.meta["Lighting"], self.meta["Location"], self.meta["Camera"], self.meta["Notes"],
                        self.event_id, self.blink_count,
                        _r(self.blink_count / minutes, 2) if minutes > 0 else "",
                        _r(self.baseline_ear), _r(self.close_thresh), self.condition,
                        self.driver_changes, len(self.reactions), self.emergencies,
                        _r(statistics.mean(self.reactions), 2) if self.reactions else ""] + self.session_cells())
        print(f"[Logger] Session {self.session_id} closed: {self.event_id} events, "
              f"{minutes:.1f} min, {self.blink_count} blinks")

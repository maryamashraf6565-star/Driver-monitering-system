"""
driver_identity.py
------------------
Per-session face recognition: "is the person driving still the person who started?"

Two OpenCV models from project/models/:
  - YuNet  (face_detection_yunet_2026may.onnx)        -> WHERE the faces are + 5 face points
  - SFace  (face_recognition_sface_..._fixed.onnx)     -> WHO it is: a 128-number "face code"

How a session goes:
  1) ENROLLING   first few seconds: the driver's face code is learned. Then EVERY face seen in
                 these seconds is searched in the stored faces (see below).
  2) VERIFIED    every check, the driver's face (= the biggest face) is compared with the
                 learned face. Similar enough -> same driver.
  3) PENDING     a DIFFERENT face is the driver for `change_after` seconds -> alert sound +
                 "NEW FACE" warning. The ORIGINAL driver now has `confirm_window` seconds to
                 confirm the change by showing their face TOGETHER with the new face.
                   - confirmed            -> the new face becomes an allowed driver (Driver 2)
                   - original face alone  -> false alarm, back to VERIFIED
  4) UNAUTHORIZED  not confirmed in time -> warning stays on (and is logged for the R Shiny UI)
                   until the original driver comes back or confirms.

Link with the login: `expected` = the Driver_ID of this session (from users.csv / --driver).
The folder of a registered driver is named after the ID: faces_images/D1, D2 ... After ENROLLING:
  - the face is in the folder of `expected`    -> login_match True
  - the face belongs to somebody else          -> login_match False -> "FACE DOES NOT MATCH LOGIN"
  - `expected` has no photos yet (first drive) -> the face is saved in their folder, login_match True
                                                  (unless it is the face of another registered driver)

Stored faces (faces_dir = app/faces_images/, one folder per person, folder name = Driver_ID):
  - face found in a folder  -> we know who it is, nothing is saved again
  - face not found          -> saved in a new folder person_1, person_2 ... (rename the folder to
                               a Driver_ID to register the person; more photos in a folder = better matching)
  The same search is done for a new face that appears later in the session.
  Being a stored face does NOT make somebody an allowed driver: a change must still be confirmed.

Only frontal faces are judged: a face turned sideways gives a bad face code, and looking
at the mirror must not look like "a different person".
"""

import os
import re
import time

import cv2 as cv
import numpy as np

from background import Background
from drowsiness import AlertSound


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "..", "models")
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2026may.onnx")
# "_fixed" = the same SFace model with its 29 unused extra inputs removed (OpenCV 5.1 refuses the original)
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec_int8bq_fixed.onnx")


class DriverIdentity:
    def __init__(self, enroll_seconds=4.0, check_every=1.0, match_thresh=0.45,
                 change_after=2.0, confirm_window=20.0, min_face=60, faces_dir=None,
                 sound_path=None, expected=None, nicknames=None):
        self.detector = cv.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.7, 0.3, 50)
        self.recognizer = cv.FaceRecognizerSF.create(SFACE_PATH, "")

        self.enroll_seconds = enroll_seconds   # time used to learn the driver's face
        self.check_every    = check_every      # seconds between identity checks (0.3 while learning the face)
        self.match_thresh   = match_thresh     # cosine similarity >= this -> same person (your photos: same 0.69-0.74, different 0.18-0.35)
        self.change_after   = change_after     # unknown face must stay this long -> "NEW FACE"
        self.confirm_window = confirm_window   # seconds the original driver has to confirm
        self.min_face       = min_face         # ignore faces narrower than this (people far behind)
        self.faces_dir      = faces_dir        # stored faces, one folder per person (None = off)
        self.expected       = expected         # Driver_ID that logged in, e.g. "D1" (None = no check)
        self.nicknames      = nicknames or {}  # {"D1": "Omar", ...}, only for the text on the screen
        self.login_match    = None             # True / False after enrolling, None = not known
        self.sound = AlertSound(sound_path)

        self.status = "enrolling"
        self.enroll_start = None
        self.enroll_codes = []
        self.enroll_people = []      # every face seen while enrolling: [codes, last face picture]
        self.stored = self._load_stored()      # stored faces: [(person name, face code), ...]
        self.names = {}              # "Driver 1" -> name of the matching stored person
        self.drivers = []            # allowed drivers: [(label, face_code), ...]; [0] = original
        self.current = None          # label of the driver on screen
        self.changes = 0             # confirmed driver changes this session

        self.unknown_start = None    # when the unknown face first became the driver
        self.pending_start = None    # when the "NEW FACE" warning started
        self.last_alarm = 0.0
        self.last_check = 0.0
        self._worker = Background(self._look)
        self.similarity = None
        self.event = None            # one-frame event name for the logger

    # ------------------------------------------------------------------------
    def _faces(self, img):
        """YuNet faces that are big enough and frontal, biggest first."""
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None:
            return []
        good = []
        for f in faces:
            if f[2] < self.min_face:
                continue
            # frontal check: nose (f[8]) should be near the middle of the two eyes (f[4], f[6])
            eye_dist = abs(f[6] - f[4]) + 1e-6
            if abs(f[8] - (f[4] + f[6]) / 2) / eye_dist > 0.25:
                continue
            good.append(f)
        return sorted(good, key=lambda f: f[2] * f[3], reverse=True)

    def _code(self, img, face):
        """128-number face code, length 1 -> cosine similarity is just a dot product."""
        aligned = self.recognizer.alignCrop(img, face)
        return self._normalize(self.recognizer.feature(aligned))

    @staticmethod
    def _normalize(code):
        code = np.asarray(code).flatten()
        return code / (np.linalg.norm(code) + 1e-9)

    def _who(self, code):
        """(label, similarity) of the best matching allowed driver, label None if no match."""
        sims = [(label, float(np.dot(code, ref))) for label, ref in self.drivers]
        label, sim = max(sims, key=lambda s: s[1])
        return (label if sim >= self.match_thresh else None), sim

    # ---- stored faces (faces_dir) ------------------------------------------------
    def _load_stored(self):
        """Reads every picture in faces_dir/<person>/ once, at the start of the session."""
        stored = []
        if not self.faces_dir or not os.path.isdir(self.faces_dir):
            return stored
        for person in sorted(os.listdir(self.faces_dir)):
            folder = os.path.join(self.faces_dir, person)
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                if not name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                img = cv.imread(os.path.join(folder, name))
                code = None if img is None else self._photo_code(img)
                if code is None:
                    print(f"[DriverIdentity] no face found in {person}/{name} -> ignored")
                else:
                    stored.append((person, code))
        print(f"[DriverIdentity] {len(stored)} stored face pictures of "
              f"{len({p for p, _ in stored})} people")
        return stored

    def _photo_code(self, img):
        h, w = img.shape[:2]
        if (w, h) == (112, 112):                   # saved by this program: already cut out
            return self._normalize(self.recognizer.feature(img))
        scale = min(1.0, 640 / max(h, w))          # big phone photos -> max 640 pixels
        img = cv.resize(img, None, fx=scale, fy=scale)
        self.detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.detector.detect(img)
        if faces is None:
            return None
        return self._code(img, max(faces, key=lambda f: f[2] * f[3]))

    def _best_stored(self, code):
        """(person, similarity) of the most similar stored face."""
        return max(((p, float(np.dot(code, c))) for p, c in self.stored),
                   key=lambda x: x[1], default=(None, 0.0))

    def _check_login(self, code, picture):
        """Is the learned face the driver who logged in? A driver without photos is registered now."""
        if not self.expected or not self.faces_dir:
            return
        person, sim = self._best_stored(code)
        known = person if sim >= self.match_thresh else None
        has_photos = any(p == self.expected for p, _ in self.stored)
        if has_photos or (known and re.fullmatch(r"D\d+", known)):
            self.login_match = (known == self.expected)
        else:                                              # first drive of this driver
            folder = os.path.join(self.faces_dir, self.expected)
            os.makedirs(folder, exist_ok=True)
            cv.imwrite(os.path.join(folder, "face_1.jpg"), picture)
            self.stored.append((self.expected, code))
            self.login_match = True
            print(f"[DriverIdentity] first drive of {self.expected} -> face registered in {folder}")
        if self.login_match:
            print(f"[DriverIdentity] face matches the login ({self.expected})")
        else:
            print(f"[DriverIdentity] FACE DOES NOT MATCH LOGIN: {self.expected} logged in, "
                  f"the face is {known or 'unknown'}")
            self._alarm(time.time())

    def _find_or_save(self, code, picture):
        """Searches a face in the stored faces; saves it only if nobody matches.
        Returns the person's name (folder name)."""
        if not self.faces_dir:
            return None
        person, sim = self._best_stored(code)
        if sim >= self.match_thresh:
            print(f"[DriverIdentity] face found in the stored faces: {person} ({sim:.2f}) -> not saved")
            return person
        n = 1
        while os.path.exists(os.path.join(self.faces_dir, f"person_{n}")):
            n += 1
        person = f"person_{n}"
        folder = os.path.join(self.faces_dir, person)
        os.makedirs(folder)
        cv.imwrite(os.path.join(folder, "face_1.jpg"), picture)
        self.stored.append((person, code))
        print(f"[DriverIdentity] new face -> saved in {os.path.normpath(folder)}")
        return person

    def _collect(self, codes, pictures):
        """While enrolling: groups the faces of every check by person."""
        for code, picture in zip(codes, pictures):
            for group in self.enroll_people:
                if np.dot(code, self._normalize(np.mean(group[0], axis=0))) >= self.match_thresh:
                    group[0].append(code)
                    group[1] = picture
                    break
            else:
                self.enroll_people.append([[code], picture])

    def _alarm(self, now):
        self.sound.play()
        self.last_alarm = now

    # ------------------------------------------------------------------------
    def _look(self, img):
        """The slow part, runs in the background: (face code, cut-out picture) of every face."""
        faces = self._faces(img)
        return [(self._code(img, f), self.recognizer.alignCrop(img, f)) for f in faces]

    def _update(self, seen, now):
        """The decisions. seen: result of _look(), biggest face first."""
        codes, pictures = [c for c, _ in seen], [p for _, p in seen]
        if not codes:
            self.unknown_start = None        # nobody (frontal) visible: nothing to judge
            return

        # ---- 1) learn the driver's face --------------------------------------
        if self.status == "enrolling":
            if self.enroll_start is None:
                self.enroll_start = now
            self.enroll_codes.append(codes[0])                 # the biggest face = the driver
            self._collect(codes, pictures)
            if now - self.enroll_start >= self.enroll_seconds and len(self.enroll_codes) >= 5:
                ref = np.mean(self.enroll_codes, axis=0)
                self.drivers.append(("Driver 1", ref / np.linalg.norm(ref)))
                self.current, self.status = "Driver 1", "verified"
                print(f"[DriverIdentity] Driver 1 learned from {len(self.enroll_codes)} samples")
                # search everybody seen so far in the stored faces (seen 3+ times = a real face)
                ref = self.drivers[0][1]
                people = [(self._normalize(np.mean(g[0], axis=0)), g[1])
                          for g in self.enroll_people if len(g[0]) >= 3]
                people.sort(key=lambda p: -float(np.dot(p[0], ref)))       # the driver first
                if people and np.dot(people[0][0], ref) >= self.match_thresh:
                    self._check_login(*people[0])              # before the search: may register them
                for i, (code, picture) in enumerate(people):
                    name = self._find_or_save(code, picture)
                    if i == 0 and np.dot(code, ref) >= self.match_thresh:
                        self.names["Driver 1"] = name
            return

        matches = [self._who(c) for c in codes]
        original_here = any(np.dot(c, self.drivers[0][1]) >= self.match_thresh for c in codes)

        # ---- 2) confirmation: original driver + unknown face together ----------
        if self.status in ("pending", "unauthorized") and original_here:
            unknown = [i for i, (label, _) in enumerate(matches) if label is None]
            if unknown:
                i = unknown[0]
                label = f"Driver {len(self.drivers) + 1}"
                self.drivers.append((label, codes[i]))
                self.current, self.status, self.changes = label, "verified", self.changes + 1
                self.event = "Driver Change Confirmed"
                self.names[label] = self._find_or_save(codes[i], pictures[i])
                print(f"[DriverIdentity] change to {label} confirmed by Driver 1")
                return

        # ---- 3) is the driver (biggest face) an allowed driver? ------------------
        label, self.similarity = matches[0]
        if label is not None:
            if self.status != "verified":
                self.event = "Driver Back"           # the unknown face left: false alarm
            self.current, self.status = label, "verified"
            self.unknown_start = self.pending_start = None
            return

        # ---- 4) unknown driver ------------------------------------------------------
        if self.status == "verified":
            if self.unknown_start is None:
                self.unknown_start = now
            elif now - self.unknown_start >= self.change_after:
                self.status, self.pending_start, self.current = "pending", now, None
                self.event = "Unknown Driver"
                self._find_or_save(codes[0], pictures[0])
                self._alarm(now)
        elif self.status == "pending" and now - self.pending_start >= self.confirm_window:
            self.status, self.event = "unauthorized", "Unauthorized Driver"
            self._alarm(now)
        elif self.status == "unauthorized" and now - self.last_alarm >= 10.0:
            self._alarm(now)                          # remind every 10 s

    # ------------------------------------------------------------------------
    def process(self, frame, clean_frame=None):
        """Checks the identity (every `check_every` s, in the background) on the clean image,
        draws on `frame`."""
        img = clean_frame if clean_frame is not None else frame
        now = time.time()
        self.event = None
        done, seen = self._worker.poll()
        if done:
            self._update(seen, now)
        wait = min(0.3, self.check_every) if self.status == "enrolling" else self.check_every
        if now - self.last_check >= wait:
            self.last_check = now
            self._worker.start(img.copy())

        confirm_left = 0.0
        if self.status == "enrolling":
            left = self.enroll_seconds - (now - self.enroll_start) if self.enroll_start else self.enroll_seconds
            text, color = f"Learning driver face... ({max(left, 0):.1f}s)", (0, 255, 255)
        elif self.status == "verified":
            sim = f" ({self.similarity:.2f})" if self.similarity is not None else ""
            name = self.names.get(self.current)
            name = self.nicknames.get(name) or name
            text, color = f"{self.current}{f': {name}' if name else ''}{sim}", (0, 200, 0)
        elif self.status == "pending":
            confirm_left = max(self.confirm_window - (now - self.pending_start), 0.0)
            text, color = f"NEW FACE! Driver 1 must confirm: {confirm_left:.0f}s", (0, 0, 255)
        else:
            text, color = "UNAUTHORIZED DRIVER", (0, 0, 255)
        cv.putText(frame, text, (30, 270), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if self.login_match is False:
            cv.putText(frame, "FACE DOES NOT MATCH LOGIN", (30, 300),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return {
            "status":         self.status,      # enrolling / verified / pending / unauthorized
            "driver":         self.current,     # "Driver 1", "Driver 2"... or None if unknown
            "person":         self.names.get(self.current),   # name in the stored faces, or None
            "login_match":    self.login_match,   # is it the driver who logged in? None = not known
            "similarity":     self.similarity,  # last cosine similarity of the driver's face
            "driver_changes": self.changes,     # confirmed changes this session
            "warning":        self.status in ("pending", "unauthorized"),
            "confirm_left":   confirm_left,     # seconds left for Driver 1 to confirm
            "event":          self.event,       # set on the frame something happened, else None
        }

    def close(self):
        self._worker.close()
        self.sound.close()

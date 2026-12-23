# Driver Monitoring System

An application for companies with drivers. A camera watches each driver, warns about unsafe behavior
in real time, and records every drive. Drivers see their own sessions; admins see all drivers and
all live cameras.

- **Real-time detection:** drowsiness, distraction, phone use, eating, drinking, smoking, seatbelt,
  hands on the wheel, and whether the right driver is in front of the camera.
- **Dashboard:** live video, safety score, statistics and a weekly summary per driver.
- **Managed in the browser:** admins add drivers, accounts and cameras. No files to edit.
- **On your own computer:** video and data are not sent to a cloud service.

> This is an assistance tool, not a certified safety product. The "emergency" stage is simulated:
> nobody is called and no vehicle is controlled.

## Quick start

You need **Windows**, [Python 3.14](https://www.python.org/downloads/),
[R 4.6](https://cran.r-project.org/) and a camera. Download this repository, open PowerShell in its
folder, and run:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # once; a large download
powershell -ExecutionPolicy Bypass -File start.ps1     # every time
```

The dashboard opens at <http://127.0.0.1:7788>.

1. **Create the admin account.** The first start asks for it; there is no default password.
2. **Add your cameras** in MANAGE. The computer's own webcam is already in the list.
3. **Add your drivers** in MANAGE, each with a username and a first password.
4. **The driver signs in**, chooses a camera and presses START SESSION, then looks at the camera with
   open eyes for the first seconds. The first session also saves the driver's face, so make sure the
   right person is in front of the camera.

## Who can do what

| | Driver | Admin |
|---|---|---|
| Start and stop sessions | own | for every driver |
| Live video | own camera | all cameras |
| Sessions and statistics | own | all |
| Drivers, cameras, accounts | – | add and remove |
| Change own password | yes | yes |

## Cameras

Every running session needs its own camera. The camera must be connected to, or reachable from, the
computer that runs the application.

| Device | Source to enter in MANAGE |
|---|---|
| Built-in or USB webcam | its number: `0`, `1`, `2`, ... |
| iPhone or Android with a webcam app (Iriun, DroidCam) | its number, usually `1` |
| Android with IP Webcam | `http://<phone address>:8080/video` |
| IP camera or dashcam | its `rtsp://` or `http://` video address |

Set network cameras to 640x480 and about 15 frames per second, otherwise the video falls behind. A
camera can be shared by all drivers or belong to one driver.

## Deployment

**One computer** (default): drivers and admins use the same computer. Nothing else can connect.

**Several devices in a private network:** `start.ps1 -Network` lets other devices open
`http://<computer address>:7788`. Create the admin account first; this only works on the computer
itself. The connection is not encrypted, so use it only in a network you trust. To reach it from
outside, put it behind a VPN or an HTTPS reverse proxy; do not open the port to the internet.

Before you plan a large fleet, note that:

- All video is processed on the one computer. Two sessions at once ran at about 13 frames per second
  each on the development laptop, so test how many yours can handle.
- The alarm sounds on that computer, not on the driver's phone. For a warning inside the car, the
  computer has to be in the car.
- Settings and sessions are stored in files, which suits a small team. A large fleet would need a
  database and a server for the video processing.

## Privacy

The application stores face photos, health profiles and driving behavior. In many countries these are
specially protected, and drivers must be informed or agree before you record them. Check the rules
that apply to you.

- Everything is stored in `data/` and `app/faces_images/`. Both are excluded from Git.
- Passwords are stored as salted hashes. Camera addresses are stored as readable text.
- Live pictures are deleted when a session ends normally; the video is not recorded.
- Unknown faces seen during the start of a session are also saved, as `person_1`, `person_2`, ...
- Removing a driver deletes the account and the registered face. The recorded sessions stay.

## How it works

```mermaid
flowchart LR
    cam[Camera] --> main[main.py]
    main --> eyes[drowsiness.py<br/>eyes]
    main --> obj[object_detector.py<br/>YOLO]
    main --> id[driver_identity.py<br/>face]
    eyes --> head[head_pose.py] --> state[state_classifier.py]
    eyes --> state
    obj --> hands[hand_tracker.py] --> state
    obj --> state
    state --> esc[escalation.py] --> log[logger.py]
    state --> log
    id --> log
    log --> csv[(Session files)] --> dash[Shiny dashboard]
    main <-->|live video, stop, I am OK| dash
```

| Module | Method |
|---|---|
| `drowsiness.py` | MediaPipe face landmarks; eye aspect ratio calibrated for each driver |
| `head_pose.py` | head direction from the same landmarks |
| `object_detector.py` | YOLO26n trained on phone, drinking, eating, smoking and seatbelt |
| `hand_tracker.py` | MediaPipe hands: hands on the wheel, hand-to-mouth movements |
| `driver_identity.py` | YuNet and SFace: does the face match the account? |
| `escalation.py` | warning, then "ARE YOU OK?", then a simulated emergency |

When two behaviors happen together, the first in this order is reported: Drowsy, Using Phone,
Drinking, Eating, Smoking, Distracted.

**Safety score:** 100 minus, for each violation, severity (1 to 5) x share of the session x 10. The
severities are in [`R_pipeline/rules.R`](R_pipeline/rules.R).

**Session files:** `data/raw/Sxx_samples.csv` (one row per second) and `Sxx_events.csv` (one row per
behavior). The columns are described in [`app/logger.py`](app/logger.py).

## Limitations

- Seatbelt and hands-on-wheel detection are not reliable yet. They are shown but do not count towards
  the safety score.
- The detection was developed and tested with very few people. Test it with your own drivers, cars
  and lighting before you rely on it, and do not use the score alone to judge a driver.
- Alarm sounds work on Windows only.

## For developers

`app/main.py` also runs without the dashboard, in its own window:

```powershell
.venv\Scripts\python app\main.py --test          # test session; keys: d = end, SPACE = I am OK, w = wheel
.venv\Scripts\python app\main.py --help          # all options
```

```
app/                 detection (Python); main.py is the entry point
R_pipeline/          statistics and scoring (R)
R_pipeline/GUI/      dashboard: login, live video, management
models/              YOLO, YuNet and SFace models
```

## Built with

[MediaPipe](https://github.com/google-ai-edge/mediapipe),
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0, or a commercial license),
[OpenCV](https://opencv.org/) with YuNet and SFace from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo), and [R Shiny](https://shiny.posit.co/).
## License & Attribution

Copyright © 2026 **Mariam Ashraf Abd El-moniem Taha**. All Rights Reserved.

You are welcome to view, download, and use this project directly from this repository for **personal, educational, or non-commercial purposes** only, provided proper credit is given to **Mariam Ashraf Taha**.

* **No Commercial Use:** Do not use this code for any commercial or revenue-generating purpose without prior written permission.
* **No Modification:** Do not modify, adapt, or create derivative works from this code.
* **No Redistribution:** Do not re-upload, copy, or distribute this code under your own name or on another platform.

See the [`LICENSE`](./LICENSE) file for the full terms.

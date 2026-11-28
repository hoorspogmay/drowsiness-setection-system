# Drowsiness Detection System

A real-time webcam demonstration that estimates drowsiness from facial landmarks. The main program combines eye and mouth measurements, head pose, gaze direction, rule-based alerts, and an SVM classifier.

> **Safety notice:** This is an educational project, not a medical or driver-safety device. Do not rely on it to decide whether it is safe to drive or operate machinery.

## Features

The primary program, `drowsiness_detection_final.py`, uses MediaPipe Face Mesh to track one face and displays:

- **Eye Aspect Ratio (EAR)** for eye closure
- **Mouth Aspect Ratio (MAR)** for yawning
- **PERCLOS**, the percentage of closed-eye frames in a rolling 900-frame window
- Estimated head pitch and gaze direction
- Rule-based and SVM drowsiness alerts
- A webcam overlay and a performance summary when the program exits

The SVM is trained at startup on generated synthetic data. Its reported metrics are not a real-world validation result.

## Requirements

- Windows 10/11 (the main program uses DirectShow to access the webcam)
- Python 3.10
- A working webcam

The project was developed with MediaPipe 0.10.9. The main program can run without an audio alert on platforms that do not provide Windows `winsound`, but some earlier demo scripts import `winsound` directly.

## Setup

Open PowerShell in the project directory. If you have not cloned the project yet, clone your repository first and change into its folder:

```powershell
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
cd <YOUR-REPOSITORY>
```

Create and activate a virtual environment, then install the main program's dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, either allow activation for the current user or use the environment's Python directly:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Alternatively, in Command Prompt:

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

Start the primary drowsiness detection demo:

```powershell
python .\drowsiness_detection_final.py
```

The program searches camera indexes 0 through 4. Allow webcam access when prompted. Press **Q** in the video window to stop the program and print its performance summary.

## Configuration

The thresholds are constants near the top of `drowsiness_detection_final.py` and can be tuned for a camera and user:

| Signal | Current trigger |
| --- | --- |
| Eye closure | EAR below `0.23` for at least 25 consecutive frames |
| Yawning | MAR above `0.65` for at least 35 consecutive frames |
| PERCLOS | More than 75% closed-eye frames in the 900-frame buffer |
| Head nod | Pitch below -18 degrees for at least 20 frames |
| Gaze | Downward gaze for at least 30 frames |
| SVM | Drowsy prediction probability above 70% |

PERCLOS uses a fixed frame count, not a clock-based window; 900 frames is approximately 30 seconds only when the camera is processing around 30 frames per second. Alerts use a four-second cooldown.

## Other scripts

These are standalone experiments and diagnostics; run them from the project directory with `python .\<filename>.py`:

| Script(s) | Purpose |
| --- | --- |
| `PERCLOS.py` | Earlier eye-closure, yawning, and PERCLOS webcam demo |
| `eyes_yawn_1.py`, `eyes_yawn_2.py`, `eyes_yawn_3.py` | Earlier iterations of eye-closure and yawn detection |
| `gaze_direction.py` | Gaze and drowsiness detection experiment |
| `head_pose.py` | Head-pose and drowsiness detection experiment |
| `face_detection.py`, `eye_detection.py`, `close_eye.py` | Haar-cascade face/eye experiments |
| `test_webcam.py` | Check whether a webcam can be opened |
| `test_mediapipe.py` | Check MediaPipe Face Mesh webcam processing |
| `alarm_test.py` | Test a Windows beep (`winsound`) |
| `notification_test.py` | Test the on-screen alert window |
| `yawning_detection.py` | Earlier mouth-opening experiment |

`git_01.py` is a legacy dlib-based experiment and imports helper modules (`EAR`, `MAR`, and `HeadPose`) that are not included here; it is not a self-contained runnable demo.

## Troubleshooting

- **No camera found:** Close other apps using the webcam, check Windows camera permissions, and confirm the webcam works in the Camera app. The main program checks indexes 0–4; the simple `test_webcam.py` uses index 0.
- **MediaPipe or package installation errors:** Verify that Python 3.10 is active and that the virtual environment is activated. Check with `python --version` and `python -m pip --version`.
- **No sound:** The main program uses `winsound` when available. Sound may be unavailable on non-Windows systems; the on-screen alert remains available.
- **Poor detection:** Use even lighting, keep your face visible and facing the camera, and tune the thresholds for your setup.

## Push to GitHub

This folder may be a local project copy rather than a Git clone. Create an empty repository on GitHub first, then replace the placeholder URL below with its HTTPS URL. Run these commands from the project directory:

```powershell
git init
git add README.md .gitignore requirements.txt *.py
git status
git commit -m "Add drowsiness detection project"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
git push -u origin main
```

For later changes:

```powershell
git add .
git status
git commit -m "Describe your changes"
git push
```

Review `git status` before committing. The local virtual environment is excluded by `.gitignore` and should not be uploaded.

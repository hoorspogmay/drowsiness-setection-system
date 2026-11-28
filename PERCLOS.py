import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
from collections import deque  # efficient rolling buffer

# ─────────────────────────────────────────
# MediaPipe Setup
# ─────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh_model = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ─────────────────────────────────────────
# Landmark Indices
# ─────────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH     = [13, 14, 78, 308]

# ─────────────────────────────────────────
# Thresholds & Parameters
# ─────────────────────────────────────────
EAR_THRESHOLD       = 0.23          # Tune: 0.20–0.27
MAR_THRESHOLD       = 0.65
EYE_CLOSED_FRAMES   = 25            # for consecutive alert (backup)
YAWN_FRAMES         = 35

PERCLOS_THRESHOLD   = 75.0          # Alert if >75% eye closure in window (common: 70–85%)
PERCLOS_WINDOW_SEC  = 30            # Time window in seconds
PERCLOS_WINDOW      = 900           # Approx frames (adjust based on your FPS; ~30 fps)

# Counters & buffers
eye_frame_counter   = 0
yawn_frame_counter  = 0
ear_history         = []            # for EAR smoothing
mar_history         = []
closed_eye_buffer   = deque(maxlen=PERCLOS_WINDOW)  # rolling buffer: 1=closed, 0=open

last_alert_time     = 0
ALERT_COOLDOWN_SEC  = 4

# ─────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────
def get_landmark_coords(landmarks, indices, w, h):
    return np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in indices])

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0

def mouth_aspect_ratio(mouth):
    vert = np.linalg.norm(mouth[0] - mouth[1])
    horiz = np.linalg.norm(mouth[2] - mouth[3])
    return vert / horiz if horiz > 0 else 0.0

def play_alarm():
    global last_alert_time
    now = time.time()
    if now - last_alert_time >= ALERT_COOLDOWN_SEC:
        winsound.Beep(1400, 400)
        last_alert_time = now

# ─────────────────────────────────────────
# Auto-detect camera
# ─────────────────────────────────────────
def find_working_camera(max_index=5):
    print("Searching for working camera...")
    for i in range(max_index + 1):
        cap_test = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap_test.isOpened():
            for _ in range(15):
                ret, f = cap_test.read()
                if ret and f is not None and f.size > 0:
                    print(f"→ Using camera index {i}")
                    return cap_test, i
            cap_test.release()
    print("No working camera found.")
    exit()

cap, camera_index = find_working_camera(max_index=4)

# Warm-up
print("Camera warming up...")
for _ in range(45):
    cap.read()
print("Ready.")

print("Drowsiness Detection Running (with PERCLOS) — Press Q to quit")

# ─────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────
frame_count = 0
fps_estimate = 30.0  # initial guess; can update dynamically if needed

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame capture failed")
        break

    frame_count += 1
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = face_mesh_model.process(rgb)
    rgb.flags.writeable = True

    status = "AWAKE"
    color = (0, 255, 0)
    perclos = 0.0

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                frame, face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

            lm = face_landmarks.landmark

            # Eyes & EAR
            left_eye  = get_landmark_coords(lm, LEFT_EYE, w, h)
            right_eye = get_landmark_coords(lm, RIGHT_EYE, w, h)
            ear_left  = eye_aspect_ratio(left_eye)
            ear_right = eye_aspect_ratio(right_eye)
            ear_raw   = (ear_left + ear_right) / 2.0

            # Mouth & MAR
            mouth_pts = get_landmark_coords(lm, MOUTH, w, h)
            mar_raw   = mouth_aspect_ratio(mouth_pts)

            # Smoothing
            ear_history.append(ear_raw)
            mar_history.append(mar_raw)
            if len(ear_history) > 5:
                ear_history.pop(0)
                mar_history.pop(0)
            ear = np.mean(ear_history) if ear_history else ear_raw
            mar = np.mean(mar_history) if mar_history else mar_raw

            # PERCLOS: add to buffer
            is_closed = 1 if ear < EAR_THRESHOLD else 0
            closed_eye_buffer.append(is_closed)

            # Compute PERCLOS only when buffer is full
            if len(closed_eye_buffer) == PERCLOS_WINDOW:
                perclos = (sum(closed_eye_buffer) / PERCLOS_WINDOW) * 100

            # Consecutive counters (backup)
            if ear < EAR_THRESHOLD:
                eye_frame_counter += 1
            else:
                eye_frame_counter = 0

            if mar > MAR_THRESHOLD:
                yawn_frame_counter += 1
            else:
                yawn_frame_counter = 0

            # Alerts: PERCLOS primary + consecutive backup
            perclos_drowsy = perclos > PERCLOS_THRESHOLD
            eye_drowsy     = eye_frame_counter >= EYE_CLOSED_FRAMES
            yawn_drowsy    = yawn_frame_counter >= YAWN_FRAMES

            if perclos_drowsy or eye_drowsy or yawn_drowsy:
                status = "DROWSY!"
                color = (0, 0, 255)
                play_alarm()

                if perclos_drowsy:
                    cv2.putText(frame, f"PERCLOS: {perclos:.1f}%", (40, 220),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                if eye_drowsy:
                    cv2.putText(frame, "EYES CLOSED", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                if yawn_drowsy:
                    cv2.putText(frame, "YAWNING", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)

            # Display values
            cv2.putText(frame, f"EAR: {ear:.2f}", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,100), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,100), 2)
            cv2.putText(frame, f"Eye cnt: {eye_frame_counter}", (40, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)

    else:
        cv2.putText(frame, "No Face Detected", (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)

    # Status bar
    cv2.putText(frame, f"Status: {status}", (w - 300, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.putText(frame, f"Cam: {camera_index}  PERCLOS: {perclos:.1f}%", (w - 300, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Drowsiness Detection (PERCLOS)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Stopped.")
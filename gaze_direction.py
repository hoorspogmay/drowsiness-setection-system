import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
from collections import deque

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

LEFT_IRIS_CENTER  = 468
RIGHT_IRIS_CENTER = 473

# Head pose landmarks
FACE_3D_POINTS = np.array([
    [0.0, 0.0, 0.0], [0.0, -330.0, -65.0],
    [-225.0, 170.0, -135.0], [225.0, 170.0, -135.0],
    [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]
], dtype=np.float64)

FACE_2D_INDICES = [1, 152, 226, 446, 57, 287]

# ─────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────
EAR_THRESHOLD       = 0.23
MAR_THRESHOLD       = 0.65
EYE_CLOSED_FRAMES   = 25
YAWN_FRAMES         = 35

HEAD_DOWN_PITCH_THRESHOLD = -18.0
HEAD_DOWN_FRAMES          = 20

PERCLOS_THRESHOLD   = 75.0
PERCLOS_WINDOW      = 900

GAZE_DOWN_RATIO     = 0.65
GAZE_SIDE_RATIO     = 0.35
GAZE_DOWN_FRAMES    = 25

eye_frame_counter   = 0
yawn_frame_counter  = 0
head_down_counter   = 0
gaze_down_counter   = 0
ear_history         = []
mar_history         = []
closed_eye_buffer   = deque(maxlen=PERCLOS_WINDOW)

last_alert_time     = 0
ALERT_COOLDOWN_SEC  = 4

# ─────────────────────────────────────────
# Helpers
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
# Camera auto-detect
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

print("Camera warming up...")
for _ in range(45):
    cap.read()
print("Ready.")

print("Drowsiness Detection Running — Press Q to quit")

# ─────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame capture failed")
        break

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = face_mesh_model.process(rgb)
    rgb.flags.writeable = True

    status = "AWAKE"
    color = (0, 255, 0)
    perclos = 0.0
    pitch_text = "Pitch: --°"
    gaze_text = "Gaze: --"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw face mesh
            mp_drawing.draw_landmarks(
                frame, face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

            # Draw iris centers (blue filled circles) – manual to avoid drawing_utils bug
            for idx in [LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER]:
                iris_lm = face_landmarks.landmark[idx]
                ix = int(iris_lm.x * w)
                iy = int(iris_lm.y * h)
                cv2.circle(frame, (ix, iy), 4, (255, 0, 0), -1)  # blue filled, radius 4

            lm = face_landmarks.landmark

            # EAR
            left_eye  = get_landmark_coords(lm, LEFT_EYE, w, h)
            right_eye = get_landmark_coords(lm, RIGHT_EYE, w, h)
            ear_raw   = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

            # MAR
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

            # PERCLOS
            closed_eye_buffer.append(1 if ear < EAR_THRESHOLD else 0)
            if len(closed_eye_buffer) == PERCLOS_WINDOW:
                perclos = (sum(closed_eye_buffer) / PERCLOS_WINDOW) * 100

            # Consecutive counters
            eye_frame_counter  += 1 if ear < EAR_THRESHOLD else -eye_frame_counter
            yawn_frame_counter += 1 if mar > MAR_THRESHOLD else -yawn_frame_counter

            # Gaze
            left_iris  = np.array([lm[LEFT_IRIS_CENTER].x * w, lm[LEFT_IRIS_CENTER].y * h])
            right_iris = np.array([lm[RIGHT_IRIS_CENTER].x * w, lm[RIGHT_IRIS_CENTER].y * h])

            avg_iris_x = (left_iris[0] + right_iris[0]) / 2
            avg_iris_y = (left_iris[1] + right_iris[1]) / 2

            # Horizontal
            eye_left  = min(np.concatenate([left_eye[:,0], right_eye[:,0]]))
            eye_right = max(np.concatenate([left_eye[:,0], right_eye[:,0]]))
            norm_x    = (avg_iris_x - eye_left) / (eye_right - eye_left + 1e-6)

            if norm_x < 0.5 - GAZE_SIDE_RATIO:
                gaze_dir = "LEFT"
            elif norm_x > 0.5 + GAZE_SIDE_RATIO:
                gaze_dir = "RIGHT"
            else:
                gaze_dir = "CENTER"

            # Vertical
            eye_top    = min(np.concatenate([left_eye[:,1], right_eye[:,1]]))
            eye_bottom = max(np.concatenate([left_eye[:,1], right_eye[:,1]]))
            norm_y     = (avg_iris_y - eye_top) / (eye_bottom - eye_top + 1e-6)

            if norm_y > GAZE_DOWN_RATIO:
                gaze_dir = "DOWN" if gaze_dir == "CENTER" else f"{gaze_dir}/DOWN"
                gaze_down_counter += 1
            else:
                gaze_down_counter = 0

            gaze_text = f"Gaze: {gaze_dir}"

            # Head Pose (kept minimal)
            # ... (insert your head pose block here if needed)

            # Alerts
            if (perclos > PERCLOS_THRESHOLD or
                eye_frame_counter >= EYE_CLOSED_FRAMES or
                yawn_frame_counter >= YAWN_FRAMES or
                gaze_down_counter >= GAZE_DOWN_FRAMES):
                status = "DROWSY!"
                color = (0, 0, 255)
                play_alarm()

                if perclos > PERCLOS_THRESHOLD:
                    cv2.putText(frame, f"PERCLOS {perclos:.1f}%", (40, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)
                if eye_frame_counter >= EYE_CLOSED_FRAMES:
                    cv2.putText(frame, "EYES CLOSED", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
                if yawn_frame_counter >= YAWN_FRAMES:
                    cv2.putText(frame, "YAWNING", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,165,255), 3)
                if gaze_down_counter >= GAZE_DOWN_FRAMES:
                    cv2.putText(frame, "GAZE DOWN", (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 3)

            # Display
            cv2.putText(frame, f"EAR: {ear:.2f}", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,100), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,100), 2)
            cv2.putText(frame, gaze_text, (40, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,255,255), 2)

    else:
        cv2.putText(frame, "No Face Detected", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,165,255), 3)

    cv2.putText(frame, f"Status: {status}", (w - 300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.putText(frame, f"Cam: {camera_index}", (w - 300, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Stopped.")
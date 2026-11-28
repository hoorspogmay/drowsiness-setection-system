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

# Head pose landmarks (selected reliable points for PnP)
FACE_3D_POINTS = np.array([
    [0.0, 0.0, 0.0],           # nose tip
    [0.0, -330.0, -65.0],      # chin
    [-225.0, 170.0, -135.0],   # left eye left corner
    [225.0, 170.0, -135.0],    # right eye right corner
    [-150.0, -150.0, -125.0],  # left mouth corner
    [150.0, -150.0, -125.0]    # right mouth corner
], dtype=np.float64)

FACE_2D_INDICES = [1, 152, 226, 446, 57, 287]  # nose, chin, L eye outer, R eye outer, L mouth, R mouth

# ─────────────────────────────────────────
# Thresholds & Parameters
# ─────────────────────────────────────────
EAR_THRESHOLD       = 0.23
MAR_THRESHOLD       = 0.65
EYE_CLOSED_FRAMES   = 25
YAWN_FRAMES         = 35

# Head pose (negative pitch = looking down)
HEAD_DOWN_PITCH_THRESHOLD = -18.0   # tune between -15 and -25
HEAD_DOWN_FRAMES          = 20      # consecutive frames

# PERCLOS
PERCLOS_THRESHOLD   = 75.0
PERCLOS_WINDOW      = 900           # ~30 seconds at 30 fps
closed_eye_buffer   = deque(maxlen=PERCLOS_WINDOW)

eye_frame_counter   = 0
yawn_frame_counter  = 0
head_down_counter   = 0
ear_history         = []
mar_history         = []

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

print("Drowsiness Detection Running (with Head Pose) — Press Q to quit")

# ─────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────
frame_count = 0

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
    pitch_text = "Pitch: --°"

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

            # PERCLOS
            is_closed = 1 if ear < EAR_THRESHOLD else 0
            closed_eye_buffer.append(is_closed)
            if len(closed_eye_buffer) == PERCLOS_WINDOW:
                perclos = (sum(closed_eye_buffer) / PERCLOS_WINDOW) * 100

            # Consecutive counters
            if ear < EAR_THRESHOLD:
                eye_frame_counter += 1
            else:
                eye_frame_counter = 0

            if mar > MAR_THRESHOLD:
                yawn_frame_counter += 1
            else:
                yawn_frame_counter = 0

            # ── Head Pose Estimation ──
            face_2d = []
            face_3d = []
            for idx in FACE_2D_INDICES:
                lm_point = lm[idx]
                x, y = int(lm_point.x * w), int(lm_point.y * h)
                face_2d.append([x, y])
                face_3d.append(FACE_3D_POINTS[FACE_2D_INDICES.index(idx)])

            face_2d = np.array(face_2d, dtype=np.float64)
            face_3d = np.array(face_3d, dtype=np.float64)

            focal_length = 1.0 * w
            center = (w / 2, h / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)

            dist_coeffs = np.zeros((4, 1))

            success, rvec, tvec = cv2.solvePnP(face_3d, face_2d, camera_matrix, dist_coeffs)

            if success:
                rmat = cv2.Rodrigues(rvec)[0]
                proj_matrix = np.hstack((rmat, tvec))
                euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)[6]

                # FIXED: properly extract scalar values
                pitch, yaw, roll = np.degrees(euler_angles.ravel())

                pitch_text = f"Pitch: {pitch:.1f}°"

                # Draw axis on nose
                nose_tip = face_2d[0].astype(int)
                nose_tip_3d = np.array([[0.0, 0.0, 1000.0]], dtype=np.float64)
                nose_tip_2d, _ = cv2.projectPoints(nose_tip_3d, rvec, tvec, camera_matrix, dist_coeffs)
                nose_tip_2d = tuple(nose_tip_2d[0][0].astype(int))

                cv2.line(frame, nose_tip, nose_tip_2d, (255, 0, 0), 3)  # blue forward

                # Head down detection
                if pitch < HEAD_DOWN_PITCH_THRESHOLD:
                    head_down_counter += 1
                else:
                    head_down_counter = 0

            # ── Alerts ──
            perclos_drowsy = perclos > PERCLOS_THRESHOLD
            eye_drowsy     = eye_frame_counter >= EYE_CLOSED_FRAMES
            yawn_drowsy    = yawn_frame_counter >= YAWN_FRAMES
            head_drowsy    = head_down_counter >= HEAD_DOWN_FRAMES

            if perclos_drowsy or eye_drowsy or yawn_drowsy or head_drowsy:
                status = "DROWSY!"
                color = (0, 0, 255)
                play_alarm()

                if perclos_drowsy:
                    cv2.putText(frame, f"PERCLOS: {perclos:.1f}%", (40, 220),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)
                if eye_drowsy:
                    cv2.putText(frame, "EYES CLOSED", (40, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
                if yawn_drowsy:
                    cv2.putText(frame, "YAWNING", (40, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,165,255), 3)
                if head_drowsy:
                    cv2.putText(frame, "HEAD NODDING!", (40, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,0,0), 3)

            # Display values
            cv2.putText(frame, f"EAR: {ear:.2f}", (40, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,100), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (40, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,100), 2)
            cv2.putText(frame, pitch_text, (40, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,255,200), 2)

    else:
        cv2.putText(frame, "No Face Detected", (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,165,255), 3)

    # Status bar
    cv2.putText(frame, f"Status: {status}", (w - 300, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.putText(frame, f"Cam: {camera_index}", (w - 300, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Drowsiness Detection (Head Pose)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Stopped.")
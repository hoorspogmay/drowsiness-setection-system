import cv2
import mediapipe as mp
import numpy as np
import time
import winsound

# ─────────────────────────────────────────
# MediaPipe Setup
# ─────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh_model = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,          # better eye/iris detection
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ─────────────────────────────────────────
# Landmark Indices (MediaPipe Face Mesh)
# ─────────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Mouth landmarks for yawning (simple 4-point version)
MOUTH = [13, 14, 78, 308]  # upper, lower, left corner, right corner

# ─────────────────────────────────────────
# Thresholds & Counters
# ─────────────────────────────────────────
EAR_THRESHOLD       = 0.25      # adjust 0.22–0.28 depending on your face/lighting
MAR_THRESHOLD       = 0.60      # adjust 0.55–0.70
EYE_CLOSED_FRAMES   = 15        # ~0.5–0.75 seconds at 30 fps
YAWN_FRAMES         = 20        # ~0.7–1 second

eye_frame_counter   = 0
yawn_frame_counter  = 0

# ─────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────
def get_landmark_coords(landmarks, indices, frame_w, frame_h):
    return np.array([
        (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
        for i in indices
    ])

def eye_aspect_ratio(eye_points):
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    C = np.linalg.norm(eye_points[0] - eye_points[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth_points):
    A = np.linalg.norm(mouth_points[0] - mouth_points[1])  # vertical
    B = np.linalg.norm(mouth_points[2] - mouth_points[3])  # horizontal
    return A / B if B > 0 else 0

def play_alarm():
    winsound.Beep(1200, 300)   # slightly higher pitch, short beep

# ─────────────────────────────────────────
# Auto-detect working camera
# ─────────────────────────────────────────
def find_working_camera(max_index=5):
    print("Searching for working camera...")
    for i in range(max_index + 1):
        cap_test = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap_test.isOpened():
            # Try to read a few frames to make sure it's really working
            for _ in range(10):
                ret, frame = cap_test.read()
                if ret and frame is not None and frame.size > 0:
                    print(f"→ Working camera found at index {i}")
                    return cap_test, i
            cap_test.release()
    print("ERROR: No working camera found after checking 0 to", max_index)
    exit()

cap, camera_index = find_working_camera(max_index=4)  # checks 0,1,2,3,4

# Short warm-up (helps some webcams initialize properly)
print("Warming up camera...")
for _ in range(30):
    cap.read()
print("Ready.")

print("Drowsiness Detection Running — Press Q to quit")

# ─────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame → exiting")
        break

    frame_h, frame_w = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False
    results = face_mesh_model.process(frame_rgb)
    frame_rgb.flags.writeable = True

    status_text  = "AWAKE"
    status_color = (0, 255, 0)   # green

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

            landmarks = face_landmarks.landmark

            # Eyes
            left_eye  = get_landmark_coords(landmarks, LEFT_EYE,  frame_w, frame_h)
            right_eye = get_landmark_coords(landmarks, RIGHT_EYE, frame_w, frame_h)
            left_EAR  = eye_aspect_ratio(left_eye)
            right_EAR = eye_aspect_ratio(right_eye)
            avg_EAR   = (left_EAR + right_EAR) / 2.0

            # Mouth
            mouth_points = get_landmark_coords(landmarks, MOUTH, frame_w, frame_h)
            mar = mouth_aspect_ratio(mouth_points)

            # Eye closed counter
            if avg_EAR < EAR_THRESHOLD:
                eye_frame_counter += 1
            else:
                eye_frame_counter = 0

            # Yawn counter
            if mar > MAR_THRESHOLD:
                yawn_frame_counter += 1
            else:
                yawn_frame_counter = 0

            # Alerts
            eye_alert  = eye_frame_counter  >= EYE_CLOSED_FRAMES
            yawn_alert = yawn_frame_counter >= YAWN_FRAMES

            if eye_alert or yawn_alert:
                status_text  = "DROWSY!"
                status_color = (0, 0, 255)  # red
                play_alarm()

                if eye_alert:
                    cv2.putText(frame, "EYES CLOSED!", (30, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                if yawn_alert:
                    cv2.putText(frame, "YAWNING!", (30, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

            # Display values
            cv2.putText(frame, f"EAR: {avg_EAR:.2f}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Eye cnt: {eye_frame_counter}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    else:
        cv2.putText(frame, "No Face Detected", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

    # Top status bar + camera info
    cv2.putText(frame, f"Status: {status_text}", (frame_w - 280, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
    cv2.putText(frame, f"Camera: {camera_index}", (frame_w - 280, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow("Drowsiness Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("System stopped.")
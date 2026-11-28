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
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ─────────────────────────────────────────
# Landmark Indices
# ─────────────────────────────────────────
# Eye landmarks (MediaPipe Face Mesh indices)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Mouth landmarks
MOUTH = [13, 14, 78, 308]  # upper, lower, left corner, right corner

# ─────────────────────────────────────────
# Thresholds & Counters
# ─────────────────────────────────────────
EAR_THRESHOLD       = 0.25   # below this = eye closed
MAR_THRESHOLD       = 0.6    # above this = yawning
EYE_CLOSED_FRAMES   = 15     # frames before eye alert triggers
YAWN_FRAMES         = 20     # frames before yawn alert triggers

eye_frame_counter  = 0
yawn_frame_counter = 0
alarm_on           = False

# ─────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────
def get_landmark_coords(landmarks, indices, frame_w, frame_h):
    return np.array([
        (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
        for i in indices
    ])

def eye_aspect_ratio(eye_points):
    # Vertical distances
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    # Horizontal distance
    C = np.linalg.norm(eye_points[0] - eye_points[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth_points):
    # Vertical distance (upper lip to lower lip)
    A = np.linalg.norm(mouth_points[0] - mouth_points[1])
    # Horizontal distance (corner to corner)
    B = np.linalg.norm(mouth_points[2] - mouth_points[3])
    return A / B

def play_alarm():
    winsound.Beep(1000, 200)  # frequency=1000Hz, duration=200ms

# ─────────────────────────────────────────
# Webcam
# ─────────────────────────────────────────
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Drowsiness Detection Running — Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_h, frame_w = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False
    results = face_mesh_model.process(frame_rgb)
    frame_rgb.flags.writeable = True

    status_text  = "Status: AWAKE"
    status_color = (0, 255, 0)  # green

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Draw face mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

            landmarks = face_landmarks.landmark

            # ── Eye Aspect Ratio ──
            left_eye  = get_landmark_coords(landmarks, LEFT_EYE,  frame_w, frame_h)
            right_eye = get_landmark_coords(landmarks, RIGHT_EYE, frame_w, frame_h)
            left_EAR  = eye_aspect_ratio(left_eye)
            right_EAR = eye_aspect_ratio(right_eye)
            avg_EAR   = (left_EAR + right_EAR) / 2.0

            # ── Mouth Aspect Ratio ──
            mouth       = get_landmark_coords(landmarks, MOUTH, frame_w, frame_h)
            mar         = mouth_aspect_ratio(mouth)

            # ── Eye Closed Logic ──
            if avg_EAR < EAR_THRESHOLD:
                eye_frame_counter += 1
            else:
                eye_frame_counter = 0

            # ── Yawn Logic ──
            if mar > MAR_THRESHOLD:
                yawn_frame_counter += 1
            else:
                yawn_frame_counter = 0

            # ── Drowsiness Decision ──
            eye_alert  = eye_frame_counter  >= EYE_CLOSED_FRAMES
            yawn_alert = yawn_frame_counter >= YAWN_FRAMES

            if eye_alert or yawn_alert:
                status_text  = "Status: DROWSY!"
                status_color = (0, 0, 255)  # red
                play_alarm()

                if eye_alert:
                    cv2.putText(frame, "EYES CLOSED!", (30, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                if yawn_alert:
                    cv2.putText(frame, "YAWNING!", (30, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

            # ── HUD Display ──
            cv2.putText(frame, f"EAR: {avg_EAR:.2f}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Eye Frames: {eye_frame_counter}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    else:
        cv2.putText(frame, "No Face Detected", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    # Status bar at top
    cv2.putText(frame, status_text, (frame_w - 250, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    cv2.imshow("Drowsiness Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("System stopped.")
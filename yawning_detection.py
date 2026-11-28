import cv2
from mediapipe.python.solutions import face_mesh
from mediapipe.python.solutions import drawing_utils as mp_drawing
from scipy.spatial import distance

# ----------------------------
# Functions
# ----------------------------
def mouth_open_ratio(landmarks, top_indices, bottom_indices, frame_w, frame_h):
    """Calculate vertical mouth opening ratio"""
    top = [(int(landmarks[i].x * frame_w), int(landmarks[i].y * frame_h)) for i in top_indices]
    bottom = [(int(landmarks[i].x * frame_w), int(landmarks[i].y * frame_h)) for i in bottom_indices]
    A = sum([distance.euclidean(t, b) for t,b in zip(top,bottom)]) / len(top)
    return A

# ----------------------------
# MediaPipe Face Mesh setup
# ----------------------------
face_mesh_model = face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Mouth landmark indices
MOUTH_TOP = [13, 14, 15]   # upper lip
MOUTH_BOTTOM = [17, 18, 19] # lower lip

MOUTH_OPEN_THRESHOLD = 15  # Adjust based on camera distance

# ----------------------------
# Webcam
# ----------------------------
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_h, frame_w = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh_model.process(frame_rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Calculate mouth opening
            mouth_ratio = mouth_open_ratio(landmarks, MOUTH_TOP, MOUTH_BOTTOM, frame_w, frame_h)

            if mouth_ratio > MOUTH_OPEN_THRESHOLD:
                cv2.putText(frame, "YAWN ALERT!", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 2)

            # Draw mesh
            mp_drawing.draw_landmarks(frame, face_landmarks, face_mesh.FACEMESH_TESSELATION)

    cv2.imshow("Yawning Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

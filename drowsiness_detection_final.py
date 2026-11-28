"""
=============================================================
  DROWSINESS DETECTION SYSTEM
  Artificial Intelligence Semester Project
=============================================================
  Component 3 : Forward Chaining — 5 IF-THEN production rules
  Component 4 : SVM classifier (RBF kernel, synthetic dataset)
  Component 5 : Python implementation — live webcam demo
  Component 6 : Performance analysis printed at exit
=============================================================
"""

# ── Standard library ──────────────────────────────────────────
import time
import warnings
from collections import deque

warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)

# winsound is Windows-only — gracefully skip on Linux/macOS
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


# =============================================================
# COMPONENT 4 — ML: SVM Classifier
# =============================================================
class DrowsinessMLClassifier:
    """
    SVM binary classifier: 0 = Alert, 1 = Drowsy.

    Features (5):
        ear      — Eye Aspect Ratio (averaged, smoothed)
        mar      — Mouth Aspect Ratio (smoothed)
        perclos  — % eye closure over 30-second rolling window
        pitch    — head pitch angle in degrees (solvePnP)
        gaze_y   — normalised vertical iris position

    Dataset:
        Synthetic samples generated from Gaussian distributions
        fitted to published EAR/MAR drowsiness statistics
        (Soukupova & Cech, 2016; Jabbar et al., 2018).
        Awake  : high EAR, low MAR, low PERCLOS, upright head
        Drowsy : low EAR, high MAR, high PERCLOS, nodding head

    Metrics reported (Component 6):
        Accuracy, Precision, Recall, F1-Score, Confusion Matrix
    """

    def __init__(self):
        # RBF kernel handles non-linear decision boundary.
        # class_weight='balanced' handles any class imbalance.
        self.model   = SVC(kernel="rbf", C=10, gamma="scale",
                           probability=True, class_weight="balanced",
                           random_state=42)
        self.scaler  = StandardScaler()
        self.trained = False
        self.metrics = {}

    # ── 4a. Synthetic dataset ─────────────────────────────────
    @staticmethod
    def generate_training_data(n_per_class=1200, seed=42):
        """
        Generate a balanced labelled dataset (n_per_class samples each).

        Awake  EAR ~ N(0.30, 0.04)   Drowsy EAR ~ N(0.19, 0.03)
        Awake  MAR ~ N(0.35, 0.08)   Drowsy MAR ~ N(0.70, 0.10)
        Awake  PERCLOS ~ N(15, 8)    Drowsy PERCLOS ~ N(65, 15)
        Awake  pitch  ~ N(0, 5)      Drowsy pitch  ~ N(-22, 6)
        Awake  gaze_y ~ N(0.40, 0.07) Drowsy ~ N(0.72, 0.08)
        """
        rng = np.random.default_rng(seed)

        awake = pd.DataFrame({
            "ear"    : rng.normal(0.30, 0.04, n_per_class).clip(0.20, 0.45),
            "mar"    : rng.normal(0.35, 0.08, n_per_class).clip(0.10, 0.65),
            "perclos": rng.normal(15.0,  8.0, n_per_class).clip(0.0,  45.0),
            "pitch"  : rng.normal(0.0,   5.0, n_per_class).clip(-15., 15.),
            "gaze_y" : rng.normal(0.40, 0.07, n_per_class).clip(0.20, 0.65),
            "label"  : 0
        })

        drowsy = pd.DataFrame({
            "ear"    : rng.normal(0.19, 0.03, n_per_class).clip(0.08, 0.27),
            "mar"    : rng.normal(0.70, 0.10, n_per_class).clip(0.50, 0.95),
            "perclos": rng.normal(65.0, 15.0, n_per_class).clip(30.0, 100.0),
            "pitch"  : rng.normal(-22., 6.0,  n_per_class).clip(-40., -8.),
            "gaze_y" : rng.normal(0.72, 0.08, n_per_class).clip(0.55, 0.95),
            "label"  : 1
        })

        df = pd.concat([awake, drowsy], ignore_index=True)
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # ── 4b. Train and evaluate ────────────────────────────────
    def train_and_evaluate(self, df):
        """
        80/20 stratified train-test split.
        StandardScaler normalisation (fit on train only).
        SVM training + full metric evaluation.
        """
        features = ["ear", "mar", "perclos", "pitch", "gaze_y"]
        X = df[features].values
        y = df["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        self.scaler.fit(X_train)
        X_train_s = self.scaler.transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        self.model.fit(X_train_s, y_train)
        self.trained = True

        y_pred = self.model.predict(X_test_s)

        self.metrics = {
            "accuracy" : accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall"   : recall_score(y_test, y_pred, zero_division=0),
            "f1"       : f1_score(y_test, y_pred, zero_division=0),
            "conf_mat" : confusion_matrix(y_test, y_pred),
            "n_train"  : len(X_train),
            "n_test"   : len(X_test),
        }

        print("\n" + "=" * 56)
        print("  COMPONENT 4 — SVM Training & Evaluation")
        print("=" * 56)
        print(f"  Dataset   : {len(df)} samples  "
              f"({(y==0).sum()} alert / {(y==1).sum()} drowsy)")
        print(f"  Train set : {len(X_train)} samples (80%)")
        print(f"  Test set  : {len(X_test)} samples  (20%)")
        print(f"  Kernel=RBF   C=10   gamma=scale   "
              f"class_weight=balanced")
        print("-" * 56)
        print(f"  Accuracy  : {self.metrics['accuracy']:.4f}")
        print(f"  Precision : {self.metrics['precision']:.4f}")
        print(f"  Recall    : {self.metrics['recall']:.4f}"
              "  <- most critical (minimize missed detections)")
        print(f"  F1 Score  : {self.metrics['f1']:.4f}")
        print("-" * 56)
        print("  Confusion Matrix (rows=actual, cols=predicted):")
        cm = self.metrics["conf_mat"]
        print(f"                 Pred Alert   Pred Drowsy")
        print(f"  Actual Alert :  TN={cm[0,0]:4d}       FP={cm[0,1]:4d}")
        print(f"  Actual Drowsy:  FN={cm[1,0]:4d}       TP={cm[1,1]:4d}")
        print("-" * 56)
        print(classification_report(y_test, y_pred,
              target_names=["Alert", "Drowsy"]))
        print("=" * 56 + "\n")

    # ── 4c. Real-time prediction ──────────────────────────────
    def predict(self, ear, mar, perclos, pitch, gaze_y):
        """Returns (label, probability). label: 0=Alert, 1=Drowsy."""
        if not self.trained:
            return -1, 0.0
        feat   = np.array([[ear, mar, perclos, pitch, gaze_y]])
        feat_s = self.scaler.transform(feat)
        label  = int(self.model.predict(feat_s)[0])
        prob   = float(self.model.predict_proba(feat_s)[0][label])
        return label, prob


# =============================================================
# COMPONENT 3 — Forward Chaining: 5 Production Rules
# =============================================================
def apply_forward_chaining(ear, mar, perclos, pitch_val,
                            eye_frames, yawn_frames,
                            head_frames, gaze_frames):
    """
    Forward Chaining Inference Engine.

    Evaluates all 5 rules against current state facts.
    Returns individual boolean alert flags per rule.
    Time complexity: O(R) where R = 5 rules (constant).

    R1: EAR < 0.23 for >= 25 frames  -> EYES CLOSED
    R2: MAR > 0.65 for >= 35 frames  -> YAWNING
    R3: PERCLOS > 75%                -> PERCLOS ALERT
    R4: pitch < -18deg for >= 20 f   -> HEAD NODDING
    R5: gaze down for >= 30 frames   -> GAZE AWAY
    """
    r1 = (ear < EAR_THRESHOLD)      and (eye_frames  >= EYE_CLOSED_FRAMES)
    r2 = (mar > MAR_THRESHOLD)      and (yawn_frames >= YAWN_FRAMES)
    r3 = (perclos > PERCLOS_THRESHOLD)
    r4 = (pitch_val < HEAD_DOWN_PITCH) and (head_frames >= HEAD_DOWN_FRAMES)
    r5 = (gaze_frames >= GAZE_DOWN_FRAMES)
    return r1, r2, r3, r4, r5


# =============================================================
# MediaPipe Setup
# =============================================================
mp_face_mesh      = mp.solutions.face_mesh
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh_model = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =============================================================
# Landmark Indices
# =============================================================
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH     = [13,  14,  78,  308]

LEFT_IRIS_CENTER  = 468
RIGHT_IRIS_CENTER = 473

FACE_3D_POINTS = np.array([
    [  0.0,    0.0,    0.0],
    [  0.0, -330.0,  -65.0],
    [-225.0,  170.0, -135.0],
    [ 225.0,  170.0, -135.0],
    [-150.0, -150.0, -125.0],
    [ 150.0, -150.0, -125.0],
], dtype=np.float64)
FACE_2D_INDICES = [1, 152, 226, 446, 57, 287]

# =============================================================
# Thresholds — exactly as documented in the report
# =============================================================
EAR_THRESHOLD     = 0.23
MAR_THRESHOLD     = 0.65
EYE_CLOSED_FRAMES = 25
YAWN_FRAMES       = 35
HEAD_DOWN_PITCH   = -18.0
HEAD_DOWN_FRAMES  = 20
PERCLOS_THRESHOLD = 75.0
PERCLOS_WINDOW    = 900
GAZE_DOWN_RATIO   = 0.65
GAZE_SIDE_RATIO   = 0.35
GAZE_DOWN_FRAMES  = 30
SMOOTH_FRAMES     = 5
ALERT_COOLDOWN_SEC = 4

# =============================================================
# State Variables
# =============================================================
eye_frame_counter  = 0
yawn_frame_counter = 0
head_down_counter  = 0
gaze_down_counter  = 0
ear_history        = []
mar_history        = []
closed_eye_buffer  = deque(maxlen=PERCLOS_WINDOW)
last_alert_time    = 0.0

total_frames      = 0
alert_frames      = 0
rule_alert_frames = 0
ml_alert_frames   = 0

# =============================================================
# Helper Functions
# =============================================================
def get_coords(landmarks, indices, w, h):
    return np.array([(landmarks[i].x * w, landmarks[i].y * h)
                     for i in indices])


def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0


def mouth_aspect_ratio(mouth):
    vert  = np.linalg.norm(mouth[0] - mouth[1])
    horiz = np.linalg.norm(mouth[2] - mouth[3])
    return vert / horiz if horiz > 0 else 0.0


def smooth(history, new_val, max_len):
    history.append(new_val)
    if len(history) > max_len:
        history.pop(0)
    return float(np.mean(history))


def play_alarm():
    global last_alert_time
    now = time.time()
    if now - last_alert_time >= ALERT_COOLDOWN_SEC:
        if HAS_WINSOUND:
            winsound.Beep(1400, 400)
        last_alert_time = now


def find_camera(max_index=5):
    print("Searching for camera...")
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            for _ in range(15):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    print(f"  Camera found at index {i}")
                    return cap, i
            cap.release()
    print("ERROR: No working camera found.")
    exit()


def draw_hud(frame, ear, mar, perclos, pitch_str, gaze_str,
             eye_cnt, status, status_color, cam_idx,
             svm_label, svm_prob, total, alert_f):
    h, w = frame.shape[:2]

    cv2.putText(frame, f"EAR:     {ear:.2f}",
                (40,  50), cv2.FONT_HERSHEY_SIMPLEX,
                0.70, (255, 255, 100), 2)
    cv2.putText(frame, f"MAR:     {mar:.2f}",
                (40,  80), cv2.FONT_HERSHEY_SIMPLEX,
                0.70, (255, 255, 100), 2)
    cv2.putText(frame, f"PERCLOS: {perclos:.1f}%",
                (40, 110), cv2.FONT_HERSHEY_SIMPLEX,
                0.70, (180, 255, 180), 2)
    cv2.putText(frame, f"Pitch:   {pitch_str}",
                (40, 140), cv2.FONT_HERSHEY_SIMPLEX,
                0.70, (180, 255, 180), 2)
    cv2.putText(frame, f"Gaze:    {gaze_str}",
                (40, 170), cv2.FONT_HERSHEY_SIMPLEX,
                0.70, (100, 255, 255), 2)
    cv2.putText(frame, f"Eye cnt: {eye_cnt}",
                (40, 196), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1)

    if svm_label >= 0:
        svm_text  = "DROWSY" if svm_label == 1 else "ALERT"
        svm_color = (0, 0, 255) if svm_label == 1 else (0, 220, 0)
        cv2.putText(frame, f"SVM: {svm_text}  ({svm_prob:.0%})",
                    (40, 228), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, svm_color, 2)

    cv2.putText(frame, f"Status: {status}",
                (w - 320, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, status_color, 3)
    cv2.putText(frame, f"Cam: {cam_idx}",
                (w - 320, 85), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2)

    if total > 0:
        pct = alert_f / total * 100
        cv2.putText(frame, f"Frames: {total}  Alert: {pct:.1f}%",
                    (40, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (180, 180, 180), 1)


# =============================================================
# COMPONENT 6 — Performance Analysis (printed at exit)
# =============================================================
def print_performance_analysis(total, alert_f, rule_f, ml_f,
                                ml_metrics):
    print("\n" + "=" * 56)
    print("  COMPONENT 6 — PERFORMANCE ANALYSIS")
    print("=" * 56)
    if total == 0:
        print("  No frames processed.")
        return

    print(f"  Total frames processed : {total}")
    print(f"  Alert frames           : {alert_f}  "
          f"({alert_f/total*100:.1f}%)")
    print(f"  Rule-triggered alerts  : {rule_f}")
    print(f"  SVM-triggered alerts   : {ml_f}")
    print()
    print("  ALERT LATENCY (at 30 fps)")
    print(f"  R1 Eye closure  : {EYE_CLOSED_FRAMES} frames = "
          f"{EYE_CLOSED_FRAMES/30:.2f}s")
    print(f"  R2 Yawning      : {YAWN_FRAMES} frames = "
          f"{YAWN_FRAMES/30:.2f}s")
    print(f"  R4 Head nodding : {HEAD_DOWN_FRAMES} frames = "
          f"{HEAD_DOWN_FRAMES/30:.2f}s")
    print(f"  R5 Gaze away    : {GAZE_DOWN_FRAMES} frames = "
          f"{GAZE_DOWN_FRAMES/30:.2f}s")
    if ml_metrics:
        print(f"  Accuracy  : {ml_metrics.get('accuracy',  0):.4f}")
        print(f"  Precision : {ml_metrics.get('precision', 0):.4f}")
        print(f"  Recall    : {ml_metrics.get('recall',    0):.4f}"
              "  <- minimize false negatives")
        print(f"  F1 Score  : {ml_metrics.get('f1',        0):.4f}")
        cm = ml_metrics.get("conf_mat")
        if cm is not None:
            print(f"  TN={cm[0,0]}  FP={cm[0,1]}  "
                  f"FN={cm[1,0]}  TP={cm[1,1]}")

# =============================================================
# STARTUP
# =============================================================
print("\n" + "=" * 56)
print("  DROWSINESS DETECTION SYSTEM — CS3703")
print("=" * 56)

print("\nStep 1: Training SVM classifier...")
ml_clf      = DrowsinessMLClassifier()
training_df = DrowsinessMLClassifier.generate_training_data(
                  n_per_class=1200)
ml_clf.train_and_evaluate(training_df)

print("Step 2: Finding camera...")
cap, camera_index = find_camera(max_index=4)

print("Step 3: Warming up camera (45 frames)...")
for _ in range(45):
    cap.read()

print("\nReady. Press Q to quit.\n")

# =============================================================
# MAIN LOOP
# =============================================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame capture failed — exiting.")
        break

    h, w = frame.shape[:2]
    total_frames += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = face_mesh_model.process(rgb)
    rgb.flags.writeable = True

    status       = "AWAKE"
    status_color = (0, 255, 0)
    ear = mar    = 0.0
    perclos      = 0.0
    pitch_str    = "--"
    pitch_val    = 0.0
    gaze_str     = "--"
    norm_y       = 0.4
    svm_label    = -1
    svm_prob     = 0.0
    eye_cnt      = eye_frame_counter

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            mp_drawing.draw_landmarks(
                frame, face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=
                    mp_drawing_styles
                    .get_default_face_mesh_tesselation_style()
            )

            lm = face_landmarks.landmark

            # ── (A) EAR ──────────────────────────────────────
            left_eye_pts  = get_coords(lm, LEFT_EYE,  w, h)
            right_eye_pts = get_coords(lm, RIGHT_EYE, w, h)
            ear_raw = (eye_aspect_ratio(left_eye_pts) +
                       eye_aspect_ratio(right_eye_pts)) / 2.0
            ear = smooth(ear_history, ear_raw, SMOOTH_FRAMES)

            # ── (B) MAR ──────────────────────────────────────
            mouth_pts = get_coords(lm, MOUTH, w, h)
            mar_raw   = mouth_aspect_ratio(mouth_pts)
            mar       = smooth(mar_history, mar_raw, SMOOTH_FRAMES)

            # ── (C) PERCLOS ──────────────────────────────────
            closed_eye_buffer.append(
                1 if ear < EAR_THRESHOLD else 0)
            if len(closed_eye_buffer) == PERCLOS_WINDOW:
                perclos = (sum(closed_eye_buffer) /
                           PERCLOS_WINDOW) * 100.0

            # ── (D) Frame counters ────────────────────────────
            eye_frame_counter = (eye_frame_counter + 1
                                 if ear < EAR_THRESHOLD else 0)
            yawn_frame_counter = (yawn_frame_counter + 1
                                  if mar > MAR_THRESHOLD else 0)
            eye_cnt = eye_frame_counter

            # ── (E) Head Pose (solvePnP) ──────────────────────
            face_2d = np.array(
                [[int(lm[i].x * w), int(lm[i].y * h)]
                 for i in FACE_2D_INDICES],
                dtype=np.float64
            )
            focal      = float(w)
            cam_mat    = np.array([[focal, 0, w/2],
                                   [0, focal, h/2],
                                   [0,     0,   1]],
                                  dtype=np.float64)
            dist_coeff = np.zeros((4, 1))

            ok, rvec, tvec = cv2.solvePnP(
                FACE_3D_POINTS, face_2d, cam_mat, dist_coeff)
            if ok:
                rmat  = cv2.Rodrigues(rvec)[0]
                proj  = np.hstack((rmat, tvec))
                euler = cv2.decomposeProjectionMatrix(proj)[6]
                pitch_val = float(np.degrees(euler.ravel()[0]))
                pitch_str = f"{pitch_val:.1f}deg"

                nose_2d     = face_2d[0].astype(int)
                tip_3d      = np.array([[0.0, 0.0, 800.0]],
                                       dtype=np.float64)
                tip_proj, _ = cv2.projectPoints(
                    tip_3d, rvec, tvec, cam_mat, dist_coeff)
                tip_2d = tuple(tip_proj[0][0].astype(int))
                cv2.line(frame, tuple(nose_2d), tip_2d,
                         (255, 80, 0), 2)

                head_down_counter = (head_down_counter + 1
                    if pitch_val < HEAD_DOWN_PITCH else 0)

            # ── (F) Gaze Direction ────────────────────────────
            li = np.array([lm[LEFT_IRIS_CENTER].x  * w,
                           lm[LEFT_IRIS_CENTER].y  * h])
            ri = np.array([lm[RIGHT_IRIS_CENTER].x * w,
                           lm[RIGHT_IRIS_CENTER].y * h])

            for pt in [li, ri]:
                cv2.circle(frame, tuple(pt.astype(int)),
                           4, (255, 50, 50), -1)

            avg_x = (li[0] + ri[0]) / 2.0
            avg_y = (li[1] + ri[1]) / 2.0

            all_x = np.concatenate([left_eye_pts[:, 0],
                                    right_eye_pts[:, 0]])
            all_y = np.concatenate([left_eye_pts[:, 1],
                                    right_eye_pts[:, 1]])
            norm_x = ((avg_x - all_x.min()) /
                      (all_x.max() - all_x.min() + 1e-6))
            norm_y = ((avg_y - all_y.min()) /
                      (all_y.max() - all_y.min() + 1e-6))

            if norm_x < (0.5 - GAZE_SIDE_RATIO):
                gaze_str = "LEFT"
            elif norm_x > (0.5 + GAZE_SIDE_RATIO):
                gaze_str = "RIGHT"
            else:
                gaze_str = "CENTER"

            if norm_y > GAZE_DOWN_RATIO:
                gaze_str = ("DOWN" if gaze_str == "CENTER"
                            else f"{gaze_str}+DOWN")
                gaze_down_counter += 1
            else:
                gaze_down_counter = 0

            # ── (G) Component 3: Forward Chaining ─────────────
            r1, r2, r3, r4, r5 = apply_forward_chaining(
                ear, mar, perclos, pitch_val,
                eye_frame_counter, yawn_frame_counter,
                head_down_counter, gaze_down_counter
            )

            # ── (H) Component 4: SVM ──────────────────────────
            svm_label, svm_prob = ml_clf.predict(
                ear, mar, perclos, pitch_val, norm_y
            )
            svm_alert = (svm_label == 1 and svm_prob > 0.70)

            # ── (I) Decision fusion: Rules OR SVM ─────────────
            rule_alert = r1 or r2 or r3 or r4 or r5

            if rule_alert or svm_alert:
                status       = "DROWSY!"
                status_color = (0, 0, 255)
                alert_frames += 1
                if rule_alert:
                    rule_alert_frames += 1
                if svm_alert:
                    ml_alert_frames += 1
                play_alarm()

                y_pos = 265
                for fired, label, color in [
                    (r1,  "EYES CLOSED",             (0,   0, 255)),
                    (r2,  "YAWNING",                 (0, 165, 255)),
                    (r3,  f"PERCLOS {perclos:.0f}%", (0,   0, 255)),
                    (r4,  "HEAD NODDING",             (255, 50,  0)),
                    (r5,  "GAZE AWAY",               (0, 255, 255)),
                    (svm_alert and not rule_alert,
                          f"SVM: DROWSY {svm_prob:.0%}",
                                                     (255,  0, 180)),
                ]:
                    if fired:
                        cv2.putText(frame, label,
                                    (40, y_pos),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.90, color, 2)
                        y_pos += 38

    else:
        cv2.putText(frame, "No Face Detected", (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 165, 255), 3)
        eye_frame_counter  = 0
        yawn_frame_counter = 0
        head_down_counter  = 0
        gaze_down_counter  = 0

    draw_hud(frame, ear, mar, perclos, pitch_str, gaze_str,
             eye_cnt, status, status_color, camera_index,
             svm_label, svm_prob, total_frames, alert_frames)

    cv2.imshow("Drowsiness Detection System — CS3703", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("User quit.")
        break

# =============================================================
# CLEANUP + FINAL REPORTS
# =============================================================
cap.release()
cv2.destroyAllWindows()
face_mesh_model.close()

print_performance_analysis(
    total_frames, alert_frames,
    rule_alert_frames, ml_alert_frames,
    ml_clf.metrics
)
print("System stopped cleanly.")
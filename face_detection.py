import cv2

# Load Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Use your working webcam setup
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # index 1 + CAP_DSHOW for Windows

if not cap.isOpened():
    print("Cannot open camera index 1")
    exit()

print("Camera index 1 opened OK")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("No frame grabbed")
        break

    # Convert to grayscale for Haarcascade
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Show video with face detection
    cv2.imshow('Face Detection', frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done")

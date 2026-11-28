import cv2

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
    
    cv2.imshow('Simple Camera Test', frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done")
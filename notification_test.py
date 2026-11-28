import cv2
import numpy as np
import time

# Create a black window
frame = np.zeros((400, 600, 3), dtype=np.uint8)

# Test notification for 5 seconds
start_time = time.time()
while True:
    temp_frame = frame.copy()
    # Display warning text
    cv2.putText(temp_frame, "DROWSINESS ALERT!", (50, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)

    cv2.imshow("Notification Test", temp_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if time.time() - start_time > 5:  # show for 5 seconds
        break

cv2.destroyAllWindows()
print("Notification test done")

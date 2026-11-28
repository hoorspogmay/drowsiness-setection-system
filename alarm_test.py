import winsound
import time

def test_alarm():
    print("Alarm will sound 3 times...")
    for i in range(3):
        winsound.Beep(2500, 500)  # frequency 2500 Hz, duration 500 ms
        time.sleep(0.2)
    print("Done!")

# Run alarm test
test_alarm()

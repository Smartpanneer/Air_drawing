import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import urllib.request

# -------------------- SETUP --------------------

cap = cv2.VideoCapture(0)

# Download model if not exists
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading model...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)
    print("Download complete")

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

ret, frame = cap.read()
canvas = np.zeros_like(frame)

prev_x, prev_y = 0, 0

draw_color = (0, 255, 0)
brush_size = 8
erase_size = 40

# -------------------- FUNCTION TO CHECK FINGER STATE --------------------

def fingers_up(landmarks):
    fingers = []

    # Index
    fingers.append(landmarks[8].y < landmarks[6].y)
    # Middle
    fingers.append(landmarks[12].y < landmarks[10].y)
    # Ring
    fingers.append(landmarks[16].y < landmarks[14].y)
    # Pinky
    fingers.append(landmarks[20].y < landmarks[18].y)
    # Thumb (x comparison for better detection)
    fingers.append(landmarks[4].x < landmarks[3].x)

    return fingers

# -------------------- MAIN LOOP --------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]

        # Draw all 21 landmark points
        for lm in hand_landmarks:
            cx = int(lm.x * w)
            cy = int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (255, 0, 255), -1)

        finger_states = fingers_up(hand_landmarks)

        index_up = finger_states[0]
        middle_up = finger_states[1]
        ring_up = finger_states[2]
        pinky_up = finger_states[3]
        thumb_up = finger_states[4]

        x = int(hand_landmarks[8].x * w)
        y = int(hand_landmarks[8].y * h)

        # -------- DRAW MODE (Only Index Finger) --------
        if index_up and not middle_up and not ring_up and not pinky_up:
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, brush_size)
            prev_x, prev_y = x, y

            cv2.putText(frame, "DRAW MODE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # -------- ERASE MODE (Index + Middle) --------
        elif index_up and middle_up:
            cv2.circle(canvas, (x, y), erase_size, (0, 0, 0), -1)
            prev_x, prev_y = 0, 0

            cv2.putText(frame, "ERASE MODE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # -------- CLEAR SCREEN (All Fingers Closed) --------
        elif not any(finger_states):
            canvas = np.zeros_like(frame)
            prev_x, prev_y = 0, 0

            cv2.putText(frame, "SCREEN CLEARED", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        else:
            prev_x, prev_y = 0, 0

        # Pointer dot
        cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

    else:
        prev_x, prev_y = 0, 0

    output = cv2.add(frame, canvas)
    cv2.imshow("Air Drawing Pro", output)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

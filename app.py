import cv2
import os
import numpy as np
import json
from tensorflow import keras
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

MODEL_PATH = "model/model.keras"
CLASS_NAMES_PATH = "model/class_names.json"
HAND_MODEL_PATH = "hand_landmarker.task"
IMG_SIZE = 64
CONF_THRESHOLD = 0.7

model = keras.models.load_model(MODEL_PATH, compile=False)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

# MEDIAPIPE HAND LANDMARKER
base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
hand_landmarker = vision.HandLandmarker.create_from_options(options)

# CAMERA SETUP
cam = cv2.VideoCapture(0)

frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output.mp4", fourcc, 20.0, (frame_width, frame_height))

# MAIN LOOP
while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    word = "No hand"

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = hand_landmarker.detect(mp_image)

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]
        h, w, _ = frame.shape

        x_vals = [lm.x for lm in landmarks]
        y_vals = [lm.y for lm in landmarks]

        x1 = int(min(x_vals) * w)
        y1 = int(min(y_vals) * h)
        x2 = int(max(x_vals) * w)
        y2 = int(max(y_vals) * h)

        pad = 20
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        hand_crop = frame[y1:y2, x1:x2]

        if hand_crop.size != 0:
            # Preprocess inline
            hand_rgb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB)
            hand_resized = cv2.resize(hand_rgb, (IMG_SIZE, IMG_SIZE))
            hand_normalized = hand_resized / 255.0
            cnn_input = np.expand_dims(hand_normalized, axis=0)
            
            preds = model.predict(cnn_input, verbose=0)

            idx = np.argmax(preds)
            conf = preds[0][idx]

            if conf > CONF_THRESHOLD:
                word = class_names[idx]
            else:
                word = "Unknown"

    # Display prediction
    cv2.putText(
        frame,
        f"Word: {word}",
        (10, frame_height - 20),
        cv2.FONT_HERSHEY_DUPLEX,
        1,
        (0, 0, 0),
        2
    )

    out.write(frame)
    cv2.imshow("Press 'q' to exit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# CLEANUP
cam.release()
out.release()
cv2.destroyAllWindows()
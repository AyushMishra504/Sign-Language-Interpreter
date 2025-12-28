# Sign Language Interpreter using CNN

This project is a real-time **Sign Language Interpreter** that uses a **Convolutional Neural Network (CNN)** to recognize hand gestures from a webcam feed.  
MediaPipe is used **only for hand detection and bounding box extraction**, while the CNN performs the actual gesture classification.

---

## Features

- 🎥 Real-time gesture recognition from webcam
- 🔤 Recognizes 36 classes: digits (0-9) and letters (A-Z)
- 🖐️ Automatic hand detection and cropping using MediaPipe
- 🧠 Custom-trained CNN model
- 📹 Video output recording

---

## 📊 Dataset Used

The model was trained on the following dataset:

**Sign Language Gesture Images Dataset (Kaggle)**  
[https://www.kaggle.com/datasets/ahmedkhanak1995/sign-language-gesture-images-dataset](https://www.kaggle.com/datasets/ahmedkhanak1995/sign-language-gesture-images-dataset)

- **Classes**: 0–9, A–Z (36 total)
- **Format**: Hand-only gesture images
- **Training**: Preprocessed to 64×64 RGB images

---

## 🧠 Project Overview

### Technology Stack:
- **Deep Learning**: TensorFlow/Keras
- **Computer Vision**: OpenCV, MediaPipe
- **Language**: Python 3.8+

### Pipeline:
```
Webcam Feed → MediaPipe (Hand Detection) → Bounding Box Crop 
→ CNN Preprocessing (64×64 RGB) → Model Prediction → Display Result
```

### Model Architecture:
- Input: 64×64×3 RGB images
- Output: 36 classes (softmax)
- Confidence threshold: 0.7

---

## 📁 Project Structure
```
Sign-Language-Interpreter/
├── app.py                      # Main application (run this)
├── hand_landmarker.task        # MediaPipe hand detection model
├── model/
│   ├── model.keras             # Trained CNN model
│   ├── gesture_cnn_model.h5    # Backup model format
│   └── class_names.json        # Class label mapping
├── sample.jpg                  # Sample image for testing
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Installation & Setup

### Prerequisites:
- Python 3.8 or higher
- Webcam/camera access

### Steps:

1. **Clone the repository:**
```bash
git clone https://github.com/AyushMishra504/sign-language-interpreter.git
cd sign-language-interpreter
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download MediaPipe model** (if not included):
   - The `hand_landmarker.task` file should be in the root directory
   - Download from [MediaPipe Solutions](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) if missing

4. **Run the application:**
```bash
python app.py
```

5. **Exit:**
   - Press **q** to quit
   - Output video is saved as `output.mp4`

---

## 🎯 Usage

1. Launch the application
2. Position your hand in front of the webcam
3. The system will:
   - Detect your hand (green bounding box)
   - Classify the gesture
   - Display the predicted label at the bottom

**Tips for best results:**
- Use good lighting
- Keep hand within the frame
- Use static gestures (dynamic gestures not yet supported)
- Ensure clear background


---

## 🔮 Future Improvements

- [ ] Temporal smoothing to reduce prediction flicker
- [ ] Support for dynamic gestures using LSTM/Transformer
- [ ] Sentence construction from continuous gestures
- [ ] Mobile deployment using TensorFlow Lite
- [ ] Data augmentation for improved robustness
- [ ] Multi-hand detection support
- [ ] GUI interface with gesture history

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## Acknowledgments

- Dataset: [Ahmed Khanak](https://www.kaggle.com/ahmedkhanak1995)
- MediaPipe by Google
- TensorFlow/Keras team

---
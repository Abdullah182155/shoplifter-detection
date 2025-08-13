# 🛒 Shoplifter Detection from Video Dataset

## 📌 Overview
This project implements a **deep learning pipeline** to classify video clips as either **Shoplifter** or **Non-Shoplifter** using a **CNN-LSTM** model.

The dataset contains two categories:

- `shoplifter` → Videos of shoplifting activities.
- `non_shoplifter` → Videos without shoplifting activities.

The pipeline includes **motion-based frame extraction**, ensuring only frames with significant movement are processed, improving accuracy and reducing unnecessary computation.

---

## 📂 Project Structure

```
.
├── app.py                   # Flask app for deployment
├── model.py                 # CNNEncoder & CNN_LSTM definitions                 # Helper 
├── Resnet_model.py                 # CNNEncoder & CNN_LSTM definitions                  
├── data/
│   ├── shoplifter/          # Shoplifting videos
│   ├── non_shoplifter/      # Non-shoplifting videos
├── model_CNN_LSTM.pth       # Saved model weights
├── Resnet_model.pth           # Full saved model
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## 🧠 Model Architecture

### 1️⃣ CNNEncoder
- Extracts **spatial features** from each frame.
- Layers:
  - Conv2D + ReLU + MaxPooling
  - Flatten
  - Fully Connected layer (256 features)

### 2️⃣ LSTM Layer
- Processes sequential frame features to learn **temporal patterns**.
- Hidden size = 128, batch-first mode.

### 3️⃣ Fully Connected Layer
- Outputs **binary classification** logits (shoplifter / non-shoplifter).

---

## ⚙️ How It Works
1. **Frame Extraction** → Reads video & extracts frames with motion.
2. **Preprocessing** → Resizes frames to `(224, 224)`, normalizes.
3. **Feature Extraction** → CNNEncoder converts frames into feature vectors.
4. **Temporal Modeling** → LSTM processes the sequence of frame features.
5. **Prediction** → Fully connected layer outputs final classification.

---

## 🚀 Installation

### 1️⃣ Clone Repository
```bash
git clone https://github.com/Abdullah182155/shoplifter-detection.git
cd shoplifter-detection
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

`requirements.txt` should contain:
```
torch
torchvision
tqdm
opencv-python
pillow
numpy
flask
```

---

## 📊 Training the Model
Run:

## 🌐 Running Flask App
Start the web app:
```bash
python app.py
```
Upload a video via the browser and get classification results.

---

## 📌 Example Prediction
- Upload `video1.mp4`
- Output:
```
Prediction: Shoplifter
Confidence: 0.95
```



## ✨ Future Improvements
- Add real-time video surveillance integration.
- Improve motion detection accuracy.
- Train on larger, more diverse datasets.

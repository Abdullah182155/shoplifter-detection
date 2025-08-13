import os
import torch
import cv2
import tempfile
import base64
from flask import Flask, request, render_template, jsonify
from torchvision import transforms 
from PIL import Image
from model import CNNEncoder, CNN_LSTM
from Resnet_model import CNNEncoderPretrained, CNN_LSTM
import logging

app = Flask(__name__)

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.debug(f"Using device: {device}")

try:
    cnn_encoder = CNNEncoderPretrained()
    cnn_encoder.to(device)
    cnn_encoder.eval()

    model = CNN_LSTM(cnn_encoder)
    model.load_state_dict(torch.load("model_CNN_LSTM_resnet18.pth", map_location=device))
    model.to(device)
    model.eval()
    logger.debug("Models loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    raise

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def to_device(tensor):
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    else:
        return tensor.to(device)

def select_top_frames(frame_probs, top_k=5, min_frame_gap=5):
    """
    Select top_k frames with highest probability ensuring at least min_frame_gap frames apart.
    If not enough, pad with next best frames.
    """
    frame_probs_sorted = sorted(frame_probs, key=lambda x: x[0], reverse=True)
    selected = []

    for prob, base64_img, idx, frame_tensor in frame_probs_sorted:
        if len(selected) >= top_k:
            break
        # Check temporal gap
        if all(abs(idx - s[2]) >= min_frame_gap for s in selected):
            selected.append((prob, base64_img, idx, frame_tensor))

    # If fewer than top_k selected, pad with remaining best frames
    if len(selected) < top_k:
        for f in frame_probs_sorted:
            if f not in selected:
                selected.append(f)
                if len(selected) >= top_k:
                    break

    # Sort selected frames by frame index (temporal order)
    selected = sorted(selected, key=lambda x: x[2])
    return selected

def extract_frames(video_path, max_frames=20, skip_frames=3):
    logger.debug(f"Extracting frames from: {video_path}")
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Failed to open video file")
            cap.release()
            return torch.zeros((max_frames, 3, 224, 224)), [], 0.0, "Failed to open video file"

        all_frames = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            try:
                pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                transformed_frame = transform(pil_frame)
                _, buffer = cv2.imencode('.jpg', frame)
                frame_base64 = base64.b64encode(buffer).decode('utf-8')
                all_frames.append((transformed_frame, frame_base64))
            except Exception as e:
                logger.error(f"Error processing frame {frame_idx}: {str(e)}")
                continue
            frame_idx += 1

        cap.release()
        logger.debug(f"Extracted {len(all_frames)} frames")

        if not all_frames:
            logger.error("No valid frames extracted")
            return torch.zeros((max_frames, 3, 224, 224)), [], 0.0, "No valid frames extracted"

        total_frames = len(all_frames)
        step = skip_frames + 1
        sampled_indices = list(range(0, total_frames, step))
        sampled_frames = [(all_frames[i][0], all_frames[i][1], i) for i in sampled_indices]

        # Pad or truncate frames for model input
        if len(sampled_frames) <= max_frames:
            selected_frames = [f[0] for f in sampled_frames]
            while len(selected_frames) < max_frames:
                selected_frames.append(selected_frames[-1] if selected_frames else torch.zeros(3, 224, 224))
        else:
            selected_frames = [sampled_frames[i][0] for i in range(max_frames)]

        # Run model on sampled frames (batch inference)
        sampled_tensors = torch.stack([f[0] for f in sampled_frames])  # (N,3,224,224)
        seq_len = max_frames
        input_batch = sampled_tensors.unsqueeze(1).repeat(1, seq_len, 1, 1, 1)
        input_batch = to_device(input_batch)

        with torch.no_grad():
            outputs = model(input_batch)
            probs = torch.sigmoid(outputs).squeeze().cpu().tolist()

        frame_probs = []
        for i, prob in enumerate(probs):
            prob_val = float(prob) if isinstance(prob, (float, int)) else prob.item()
            frame_probs.append((prob_val, sampled_frames[i][1], sampled_frames[i][2], sampled_frames[i][0]))

        if not frame_probs:
            logger.error("No valid frames processed")
            return torch.stack(selected_frames), [], 0.0, "No valid frames processed"

        # Fast top frame selection with spacing
        top_frames = select_top_frames(frame_probs, top_k=5, min_frame_gap=5)
        top_frames_base64 = [f[1] for f in top_frames]

        frames_tensor = torch.stack(selected_frames).unsqueeze(0)
        frames_tensor = to_device(frames_tensor)

        with torch.no_grad():
            output = model(frames_tensor)
            overall_prob = torch.sigmoid(output).item()

        logger.debug(f"Overall probability: {overall_prob}, Top frames selected: {len(top_frames_base64)}")
        return torch.stack(selected_frames), top_frames_base64, overall_prob, None

    except Exception as e:
        logger.error(f"Error in extract_frames: {str(e)}")
        if 'cap' in locals():
            cap.release()
        return torch.zeros((max_frames, 3, 224, 224)), [], 0.0, str(e)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        logger.debug("Received POST request")
        if "video" not in request.files:
            logger.error("No video uploaded")
            return jsonify({"error": "No video uploaded"}), 400

        file = request.files["video"]
        if file.filename == "":
            logger.error("No file selected")
            return jsonify({"error": "No file selected"}), 400

        allowed_extensions = {'.mp4', '.avi'}
        if not os.path.splitext(file.filename)[1].lower() in allowed_extensions:
            logger.error(f"Unsupported file format: {file.filename}")
            return jsonify({"error": "Unsupported file format, please upload MP4 or AVI"}), 400

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                file.save(tmp.name)
                video_path = tmp.name
                logger.debug(f"Saved video to: {video_path}")

            frames, top_frames_base64, prob, error = extract_frames(video_path)
            if error:
                os.remove(video_path)
                logger.error(f"Frame extraction error: {error}")
                return jsonify({"error": error}), 400

            os.remove(video_path)
            prediction = 1 if prob > 0.5 else 0
            logger.debug(f"Prediction: {prediction}, Probability: {prob}, Frames returned: {len(top_frames_base64)}")
            return jsonify({
                "probability": prob,
                "prediction": int(prediction),
                "message": "Suspicious Activity Detected" if prob > 0.5 else "No Suspicious Activity",
                "top_frames": top_frames_base64
            })

        except Exception as e:
            if 'video_path' in locals() and os.path.exists(video_path):
                os.remove(video_path)
            logger.error(f"Error processing request: {str(e)}")
            return jsonify({"error": f"Server error: {str(e)}"}), 500

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

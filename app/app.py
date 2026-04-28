from flask import Flask, render_template, Response, jsonify
from src.webcam_detection_logger import WorkerSafetyDetector
import os

app = Flask(__name__)

# ✅ FIXED PATHS - Direct Windows paths (no BASE_DIR mess)
MODEL_PATH = r"F:\Worker_Safety_AI\models\best.pt"
SAVE_DIR = r"F:\Worker_Safety_AI\runs\webcam_detections"

# Verify files exist before starting
if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: Model not found at {MODEL_PATH}")
    print("Please check your YOLO training output path")
    exit(1)

print(f"✅ Model loaded: {MODEL_PATH}")
detector = WorkerSafetyDetector(model_path=MODEL_PATH, save_dir=SAVE_DIR)

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video_feed')
def video_feed():
    return Response(detector.stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    return jsonify({
        "status": detector.current_status,
        "worker_count": detector.worker_count,
        "posture": detector.current_posture
    })

if __name__ == "__main__":
    print("🚀 Starting Worker Safety Monitor on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
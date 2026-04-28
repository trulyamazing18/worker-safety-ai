import cv2
import os
import threading
import queue
import time
from ultralytics import YOLO
import mediapipe as mp


class WorkerSafetyDetector:
    def __init__(self, model_path=None, save_dir="logs", conf=0.4, imgsz=320):

        # =========================
        # FIXED MODEL PATH
        # =========================
        if model_path is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            model_path = os.path.join(base_dir, "models", "best.pt")

        # Load YOLO model
        self.model = YOLO(model_path)

        # Save directory
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.save_dir = os.path.join(base_dir, save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        self.conf = conf
        self.imgsz = imgsz

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.5
        )

        # Shared state
        self.current_status = "Scanning..."
        self.current_posture = "Stable"
        self.worker_count = 0

        # Performance
        self.frame_count = 0
        self.fps = 0
        self.prev_time = time.time()

        self.frame_queue = queue.Queue(maxsize=5)
        self.stop_flag = threading.Event()

        threading.Thread(target=self._webcam_thread, daemon=True).start()

    def _webcam_thread(self):
        cap = cv2.VideoCapture(0)

        cap.set(3, 640)
        cap.set(4, 480)

        while not self.stop_flag.is_set():
            ret, frame = cap.read()

            if ret:
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                self.frame_queue.put(frame)
            else:
                self.worker_count = 0
                self.current_status = "NO WORKER"

        cap.release()

    def process_frame(self, frame):

        self.frame_count += 1
        frame = cv2.resize(frame, (640, 480))

        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False
        )[0]

        labels = [self.model.names[int(c)] for c in results.boxes.cls.tolist()]

        worker_boxes = []

        for box in results.boxes:
            cls = int(box.cls[0])
            label = self.model.names[cls]
            conf = float(box.conf[0])

            if label == "person" and conf > 0.4:
                worker_boxes.append(box)

        self.worker_count = len(worker_boxes)

        if self.worker_count == 0:
            self.current_status = "NO WORKER"
        else:
            if 'helmet' not in labels and 'vest' not in labels:
                self.current_status = "🚨 MISSING ALL PPE"
            elif 'helmet' not in labels:
                self.current_status = "⚠️ MISSING HELMET"
            elif 'vest' not in labels:
                self.current_status = "⚠️ MISSING VEST"
            else:
                self.current_status = "✅ PPE COMPLIANT"

        run_pose = self.frame_count % 3 == 0
        self.current_posture = "Stable"

        if run_pose:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_res = self.pose.process(rgb)

            if pose_res.pose_landmarks:
                landmarks = pose_res.pose_landmarks.landmark
                if (landmarks[0].y - landmarks[11].y) > 0.08:
                    self.current_posture = "FATIGUE"

        annotated = results.plot()

        color = (0, 0, 255) if "MISSING" in self.current_status else (0, 255, 0)

        cv2.putText(annotated, self.current_status, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        cv2.putText(annotated, f"Workers: {self.worker_count}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.putText(annotated, f"Posture: {self.current_posture}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        curr_time = time.time()
        self.fps = 1 / (curr_time - self.prev_time)
        self.prev_time = curr_time

        cv2.putText(annotated, f"FPS: {int(self.fps)}", (500, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return annotated

    def stream(self):
        while not self.stop_flag.is_set():

            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                processed = self.process_frame(frame)

                _, buffer = cv2.imencode(
                    '.jpg',
                    processed,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                )

                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' +
                    buffer.tobytes() +
                    b'\r\n'
                )
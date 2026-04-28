from ultralytics import YOLO
import torch

if __name__ == "__main__":
    # Check GPU
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load YOLOv8 model
    model = YOLO("yolov8n.pt")

    # Train using GPU, no multiprocessing workers
    model.train(
        data="F:/20250731-ppe2286y/data.yaml",
        epochs=20,
        imgsz=640,
        device=0,      # GPU
        workers=0      # Critical: disables multiprocessing on Windows
    )
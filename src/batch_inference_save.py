from ultralytics import YOLO
import os

# Load model
model_path = r"F:\Worker_Safety_AI\models\best.pt"
model = YOLO(model_path)

# Folder with images
test_folder = r"F:\20250731-ppe2286y\valid\images"  

# Where to save predictions
save_dir = r"C:\Users\Hp\OneDrive\Desktop\UDP\runs\predictions"
os.makedirs(save_dir, exist_ok=True)

# Run inference
results = model.predict(source=test_folder, imgsz=640, conf=0.5)

# Save each image manually
for i, r in enumerate(results):
    # r.plot() returns a NumPy image with boxes drawn
    img = r.plot()
    # Save using OpenCV
    import cv2
    filename = os.path.join(save_dir, f"prediction_{i}.jpg")
    cv2.imwrite(filename, img)

print("Inference complete. Predictions saved to:", save_dir)
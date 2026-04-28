# Smart Industrial Safety Monitoring System

## Overview  
This project is a computer vision–based system built to improve safety in industrial environments. It focuses on detecting whether workers are following basic safety practices like wearing protective equipment and maintaining proper posture.

The system uses a trained deep learning model to process images or video streams and flag unsafe situations in real time.

---

## What it does  
- Detects personal protective equipment (PPE) such as helmets  
- Monitors worker posture for unsafe positions  
- Supports real-time detection using a webcam  
- Allows batch processing on images or videos  
- Logs detections for later analysis  

---

## How it works  
The project is built around a trained PyTorch model (`.pt` file). Detection scripts use this model along with OpenCV to process frames and identify safety violations.

Different scripts handle different tasks:
- real-time webcam monitoring  
- posture detection  
- PPE detection  
- batch inference  

---

## Project Structure  

Smart-Industrial-Safety-Monitoring-System/
│
├── src/              # detection and ML logic
├── models/           # trained model files (best.pt, last.pt)
├── app/              # optional Flask app
│   ├── templates/
│   │   └── index.html
│   └── static/
├── README.md
├── requirements.txt

---

## Setup  

Clone the repository:

git clone https://github.com/your-username/Smart-Industrial-Safety-Monitoring-System.git
cd Smart-Industrial-Safety-Monitoring-System

Install dependencies:

pip install -r requirements.txt

---

## Running the project  

For webcam-based detection:

python src/webcam_detection_logger.py

For running inference on saved data:

python src/batch_inference_save.py

---

## Model  
The project uses a trained `.pt` model located in the `models/` folder.  
`best.pt` is the main model used for inference.

---

## Notes  
- Make sure your system has a working webcam for real-time detection  
- If paths don’t work, check that the model file path is correct (`models/best.pt`)  
- This project was tested locally (Windows environment)

---

## Future improvements  
- Add a proper dashboard for monitoring  
- Integrate alert system (email/SMS)  
- Improve detection accuracy with more training data  
- Deploy as a web application  

---

## Author  
Hrushikesh Jadhav

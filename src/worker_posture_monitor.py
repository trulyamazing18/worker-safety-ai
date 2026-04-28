import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def check_posture(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)
    if result.pose_landmarks:
        landmarks = result.pose_landmarks.landmark
        head_drop = landmarks[0].y - landmarks[11].y
        if head_drop > 0.08:
            return "Fatigue Detected"
    return None
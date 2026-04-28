import cv2
import mediapipe as mp
import os

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_draw = mp.solutions.drawing_utils

# Correct dataset path
dataset_path = r"F:\Worker_Safety_AI\pose_dataset"

for img_name in os.listdir(dataset_path):

    img_path = os.path.join(dataset_path, img_name)
    image = cv2.imread(img_path)

    if image is None:
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:

        mp_draw.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        landmarks = results.pose_landmarks.landmark

        # Head
        head_x = landmarks[0].x
        head_y = landmarks[0].y

        # Shoulders
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]

        # Hip
        left_hip = landmarks[23]

        # Calculations
        shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
        head_drop = head_y - left_shoulder.y
        body_tilt = abs(head_x - left_hip.x)

        if head_drop > 0.08:
            text = "Fatigue Posture Detected"

        elif shoulder_diff > 0.05:
            text = "Unstable Body Position"

        elif body_tilt > 0.1:
            text = "Body Leaning - Unsafe"

        else:
            text = "Normal Safe Posture"

        cv2.putText(
            image,
            text,
            (20,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

    cv2.imshow("Worker Posture Detection", image)

    if cv2.waitKey(50) == 27:
        break

cv2.destroyAllWindows()
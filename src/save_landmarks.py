# save_landmarks.py
import cv2, mediapipe as mp, csv, numpy as np

mp_pose = mp.solutions.pose

def extract_landmarks(video_path, csv_out):
    cap = cv2.VideoCapture(video_path)
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cols = ['frame','landmark','x','y','z','visibility']
    with open(csv_out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        frame_idx = 0
        while True:
            ret, img = cap.read()
            if not ret:
                break
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = pose.process(img_rgb)
            if res.pose_landmarks:
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    writer.writerow([frame_idx, i, lm.x, lm.y, lm.z, getattr(lm,'visibility',0)])
            frame_idx += 1
    cap.release()

if __name__ == '__main__':
    extract_landmarks('./example/golf_sample.mp4', 'your_video_landmarks.csv')
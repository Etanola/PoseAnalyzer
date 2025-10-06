import cv2
import mediapipe as mp
import numpy as np

# MediaPipeのセットアップ
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_selfie_segmentation = mp.solutions.selfie_segmentation
segment = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

# 動画の読み込み
input_path = "../example/golf_sample2.mp4"
output_path = "../example/output_pose.mp4"

cap = cv2.VideoCapture(input_path)

# 出力動画の設定
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

# Poseモデル初期化
with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,  # 0=軽量 / 2=高精度
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # RGB変換
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        seg_result = segment.process(image_rgb)
        condition = seg_result.segmentation_mask > 0.5
        white_bg = 255 * np.ones_like(image, dtype=np.uint8)
        frame_nobg = np.where(condition[..., None], image, white_bg)
        results = pose.process(cv2.cvtColor(frame_nobg, cv2.COLOR_BGR2RGB))

        # 検出結果を描画
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame_nobg,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
            )

        out.write(frame_nobg)

        # ↓リアルタイムプレビュー（任意）
        cv2.imshow('Pose Overlay', frame_nobg)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ 出力完了：{output_path}")

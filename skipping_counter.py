import cv2
import mediapipe as mp
import time
import collections

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

counter = 0
stage = "down"
last_count_time = 0
baseline = None  # Inisialisasi eksplisit
y_history = collections.deque(maxlen=3)

with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=1
) as pose:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Titik Hidung
            nose_y = landmarks[mp_pose.PoseLandmark.NOSE.value].y
            y_history.append(nose_y)
            avg_y = sum(y_history) / len(y_history)

            # Skala Tubuh (Bahu ke Pinggul)
            shoulder_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y
            hip_y = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y
            body_size = abs(hip_y - shoulder_y)
            
            # AMBANG BATAS: Gunakan 10% - 15% (0.1 atau 0.15)
            jump_threshold = body_size * 0.30
            
            # Inisialisasi baseline jika belum ada
            if baseline is None:
                baseline = avg_y

            current_time = time.time()

            # LOGIKA HITUNG
            # Naik (Hidung melewati batas target)
            if avg_y < baseline - jump_threshold and stage == "down":
                stage = "up"

            # Turun (Mendarat kembali)
            elif avg_y > baseline - (jump_threshold * 0.2) and stage == "up":
                if current_time - last_count_time > 0.35:
                    counter += 1
                    stage = "down"
                    last_count_time = current_time
                    # Update baseline sedikit agar mengikuti pergeseran posisi
                    baseline = (baseline * 0.9) + (avg_y * 0.1)

            # Visualisasi Garis Target (Opsional untuk Debug)
            h, w, _ = image.shape
            cv2.line(image, (0, int(baseline * h)), (w, int(baseline * h)), (0, 255, 255), 1) # Garis Lantai
            cv2.line(image, (0, int((baseline - jump_threshold) * h)), (w, int((baseline - jump_threshold) * h)), (0, 0, 255), 2) # Garis Target

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # UI
        cv2.rectangle(image, (0,0), (250, 80), (245, 117, 16), -1)
        cv2.putText(image, f'REPS: {counter}', (10,45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
        cv2.putText(image, f"STAGE: {stage}", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(image, "Tekan 'R' untuk Reset Baseline", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

        cv2.imshow('Skipping Counter Pro', image)
        
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'): 
            break
        elif key & 0xFF == ord('r'): # Reset Manual
            baseline = avg_y
            print("Baseline Reset!")

    cap.release()
    cv2.destroyAllWindows()
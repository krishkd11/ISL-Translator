import os
import csv
import cv2
import numpy as np
import mediapipe as mp

# ── Configuration ──
RAW_DIR = 'raw_dataset'
VIDEO_DIR = 'video_landmark_data'
KEYFRAMES = 30

os.makedirs(VIDEO_DIR, exist_ok=True)

print("╔════════════════════════════════════════════════════════╗")
print("║  ISL DATASET EXTRACTOR (DYNAMIC VIDEOS ONLY)           ║")
print("╚════════════════════════════════════════════════════════╝\n")

if not os.path.exists(RAW_DIR):
    print(f"❌ ERROR: Cannot find '{RAW_DIR}' folder.")
    print("Please create a folder named 'raw_dataset', inside it create 'word', and place your Kaggle class folders inside.")
    exit()

# ── Initialize MediaPipe ──
mp_hands = mp.solutions.hands
# static_image_mode=False is critical for dynamic video tracking
hands_vid = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

def extract_landmarks(results):
    flat = [0.0] * 126
    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_handedness in enumerate(results.multi_handedness):
            label = hand_handedness.classification[0].label # 'Left' or 'Right'
            offset = 63 if label == 'Right' else 0
            hand_landmarks = results.multi_hand_landmarks[idx]
            for j, lm in enumerate(hand_landmarks.landmark):
                flat[offset + j*3] = lm.x
                flat[offset + j*3 + 1] = lm.y
                flat[offset + j*3 + 2] = lm.z
    return flat

# ── Process Videos (Dynamic Words from Kaggle) ──
word_path = os.path.join(RAW_DIR, 'word')
if os.path.exists(word_path):
    csv_path = os.path.join(VIDEO_DIR, 'word_video.csv')
    print(f"\n🎬 Processing Kaggle Videos for: DYNAMIC WORDS...")
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([f"f_{i}" for i in range(KEYFRAMES * 126)] + ["label"])
        
        for label in os.listdir(word_path):
            label_path = os.path.join(word_path, label)
            if not os.path.isdir(label_path): continue
            
            success_count = 0
            for vid_name in os.listdir(label_path):
                vid_path = os.path.join(label_path, vid_name)
                cap = cv2.VideoCapture(vid_path)
                
                frames_data = []
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    results = hands_vid.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if results.multi_hand_landmarks:
                        frames_data.append(extract_landmarks(results))
                cap.release()
                
                if len(frames_data) > 5: # Need at least a few valid frames
                    frames_arr = np.array(frames_data)
                    # Sample exactly 30 keyframes
                    idx = np.linspace(0, len(frames_arr)-1, KEYFRAMES, dtype=int)
                    sampled = frames_arr[idx].flatten()
                    writer.writerow(list(sampled) + [label])
                    success_count += 1
                    
            print(f"  ✔ [{label}]: Extracted {success_count} valid videos")

print("\n🎉 DONE! Your dynamic dataset has been successfully built.")
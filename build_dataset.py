import os
import csv
import cv2
import numpy as np
import mediapipe as mp

# ── Configuration ──
RAW_DIR = 'raw_dataset'
DATA_DIR = 'real_landmark_data'
VIDEO_DIR = 'video_landmark_data'
KEYFRAMES = 30

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

print("╔════════════════════════════════════════════════════════╗")
print("║  ISL DATASET EXTRACTOR (FOR KAGGLE RAW IMAGES/VIDEOS)  ║")
print("╚════════════════════════════════════════════════════════╝\n")

if not os.path.exists(RAW_DIR):
    print(f"❌ ERROR: Cannot find '{RAW_DIR}' folder.")
    print("Please create a folder named 'raw_dataset', inside it create 'alphabet', 'number', or 'word', and place your Kaggle class folders inside those.")
    exit()

# ── Initialize MediaPipe ──
mp_hands = mp.solutions.hands
hands_img = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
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

# ── Process Images (Static Signs from Kaggle) ──
for mode in ['number','alphabet','static_word']:
    mode_path = os.path.join(RAW_DIR, mode)
    if not os.path.exists(mode_path): continue
    
    csv_path = os.path.join(DATA_DIR, f'{mode}_landmarks.csv')
    print(f"\n📸 Processing Kaggle Images for: {mode.upper()}...")
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([f"p_{i}" for i in range(126)] + ["label"])
        
        for label in os.listdir(mode_path):
            label_path = os.path.join(mode_path, label)
            if not os.path.isdir(label_path): continue
            
            success_count = 0
            fail_count = 0
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                
                # Try to read the image (Kaggle datasets often have corrupted files)
                img = cv2.imread(img_path)
                if img is None: 
                    fail_count += 1
                    continue
                
                # Convert BGR (OpenCV) to RGB (MediaPipe)
                results = hands_img.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                
                if results.multi_hand_landmarks:
                    landmarks = extract_landmarks(results)
                    writer.writerow(landmarks + [label])
                    success_count += 1
                else:
                    fail_count += 1
                    
            print(f"  ✔ [{label}]: Extracted {success_count} hands | Skipped {fail_count} (No hands/Corrupted)")



print("\n🎉 DONE! Your CSV dataset has been successfully built from the Kaggle raw files.")
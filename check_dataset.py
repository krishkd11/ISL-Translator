
import os
import pandas as pd

files = {
    "Alphabet": "real_landmark_data/alphabet_landmarks.csv",
    "Numbers": "real_landmark_data/number_landmarks.csv",
    "Static Words": "real_landmark_data/static_word_landmarks.csv",
    "Dynamic Words": "video_landmark_data/word_video.csv"
}

for name, path in files.items():
    print("\n", "=" * 40)
    print(name)

    if not os.path.exists(path):
        print("Dataset not found:", path)
        continue

    df = pd.read_csv(path)

    print("Total samples:", len(df))
    print("Total columns:", len(df.columns))

    if "label" in df.columns:
        print("\nSamples per class:")
        print(df["label"].value_counts().sort_index())
    else:
        print("Label column missing!")

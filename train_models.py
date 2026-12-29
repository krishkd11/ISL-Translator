import os, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ── TensorFlow / Keras ───────────────────────────────────────
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout,
    BatchNormalization, LSTM, Bidirectional,
    GlobalAveragePooling1D, LayerNormalization, Input
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

class LiveComparisonCallback(tf.keras.callbacks.Callback):
    def __init__(self, model_name):
        super().__init__()
        self.model_name = model_name
        self.base_paper_acc = 0.81 # SignFlow baseline
        self.epochs_list = []
        self.val_acc_list = []
        self.train_acc_list = [] # Tracks total training accuracy
        
        plt.ion() 
        self.fig, self.ax = plt.subplots(figsize=(8, 5))

    def on_epoch_end(self, epoch, logs=None):
        self.epochs_list.append(epoch + 1)
        self.val_acc_list.append(logs.get('val_accuracy', 0))
        self.train_acc_list.append(logs.get('accuracy', 0)) # Grab training accuracy

        self.ax.clear()
        model_color = '#FFC107' if 'LSTM' in self.model_name else '#2196F3'
        train_color = '#4CAF50' # Green for training line
        
        # Plot Total Training Accuracy (Green Line)
        self.ax.plot(self.epochs_list, self.train_acc_list, marker='^', color=train_color, linestyle='-', alpha=0.8, label=f'Your {self.model_name} (Train Acc)')
        
        # Plot Validation Accuracy (Yellow/Blue Line)
        self.ax.plot(self.epochs_list, self.val_acc_list, marker='o', color=model_color, label=f'Your {self.model_name} (Val Acc)')
        
        # Plot Base Paper Baseline (Red Dashed Line)
        self.ax.axhline(y=self.base_paper_acc, color='red', linestyle='--', linewidth=2, label='Base Paper (SignFlow: 81%)')

        self.ax.set_ylim([0, 1.15]) # Expanded to fit all three labels
        self.ax.set_xlabel('Epochs', fontweight='bold')
        self.ax.set_ylabel('Accuracy', fontweight='bold')
        self.ax.set_title(f'Live Training: {self.model_name} vs. Base Paper', fontweight='bold')
        self.ax.legend(loc='lower right')
        self.ax.grid(True, linestyle='--', alpha=0.6)

        plt.draw()
        plt.pause(0.01)

    def on_train_end(self, logs=None):
        if len(self.val_acc_list) > 0:
            final_val = self.val_acc_list[-1]
            final_train = self.train_acc_list[-1]
            final_epoch = self.epochs_list[-1]
            model_color = '#FFC107' if 'LSTM' in self.model_name else '#2196F3'
            train_color = '#4CAF50'
            
            # Validation Text Stamp
            self.ax.text(final_epoch, final_val + 0.04, f'Val: {final_val*100:.1f}%', 
                         color='black', fontweight='bold', ha='right', va='bottom',
                         bbox=dict(facecolor=model_color, alpha=0.8, edgecolor='black'))
            
            # Training Text Stamp
            self.ax.text(final_epoch, final_train - 0.06, f'Train: {final_train*100:.1f}%', 
                         color='white', fontweight='bold', ha='right', va='top',
                         bbox=dict(facecolor=train_color, alpha=0.8, edgecolor='black'))

            # Base Paper Text Stamp
            self.ax.text(final_epoch, self.base_paper_acc + 0.03, '81.0%', 
                         color='white', fontweight='bold', ha='right', va='bottom',
                         bbox=dict(facecolor='red', alpha=0.8, edgecolor='black'))
            plt.draw()

        plt.ioff()
        plt.savefig(f'{self.model_name}_live_comparison.png', dpi=300, bbox_inches='tight')
        print(f"  ✔ Live chart saved as {self.model_name}_live_comparison.png")
        plt.show() 
        
# ── Paths & Config ────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR   = os.path.join(BASE_DIR, 'real_landmark_data')
VIDEO_DIR  = os.path.join(BASE_DIR, 'video_landmark_data')

os.makedirs(MODELS_DIR, exist_ok=True)

KEYFRAMES = 30
N_FEAT    = 126

# ── Math Utilities ────────────────────────────────────────────
def normalise_landmarks(flat):
    arr = np.array(flat, dtype=float)
    result = arr.copy()
    for offset in [0, 63]:
        chunk = arr[offset:offset+63].reshape(21, 3)
        if np.sum(np.abs(chunk)) < 1e-6: continue
        wrist = chunk[0].copy()
        chunk -= wrist
        scale = np.max(np.linalg.norm(chunk, axis=1))
        if scale > 1e-6: chunk /= scale
        result[offset:offset+63] = chunk.flatten()
    return result

# ── Static Model Training (RF + CNN) ──────────────────────────
def train_static(mode):
    print(f"\n⚙ Training [{mode.upper()}] — Static RF + 1D CNN...")
    img_path = os.path.join(DATA_DIR, f'{mode}_landmarks.csv')
    if not os.path.exists(img_path):
        print(f"  ❌ No image data for {mode}. Skipping.")
        return

    df = pd.read_csv(img_path)
    feat_cols = [c for c in df.columns if c != 'label']
    df[feat_cols] = df[feat_cols].apply(lambda row: pd.Series(normalise_landmarks(row.values)), axis=1)

    valid = df['label'].value_counts()
    df = df[df['label'].isin(valid[valid >= 2].index)]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    X, y = df.drop('label', axis=1), df['label']
    print(f"  > Labels: {y.nunique()} | Base Samples: {len(df)}")

    # CPU OPTIMIZATION 1: Cut augmentation from 3x to 1x
    aug = []
    for _ in range(1):
        Xn = X.copy() + np.random.normal(0, 0.007, X.shape)
        Xn['label'] = y.values
        aug.append(Xn)
    df2 = pd.concat([df] + aug, ignore_index=True).sample(frac=1, random_state=42)
    X2, y2 = df2.drop('label', axis=1), df2['label']

    X_tr, X_te, y_tr, y_te = train_test_split(X2, y2, test_size=0.15, random_state=42, stratify=y2)

    # 1. Random Forest
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight='balanced', random_state=42)
    rf.fit(X_tr, y_tr)
    with open(os.path.join(MODELS_DIR, f'isl_{mode}_rf.pkl'), 'wb') as f:
        pickle.dump(rf, f)
    print(f"  ✔ RF Accuracy:  {rf.score(X_te, y_te)*100:.1f}%")

    # 2. 1D CNN
    le = LabelEncoder()
    le.fit(y2)
    nc = len(le.classes_)
    Xt, Xe = X_tr.values.reshape(-1, N_FEAT, 1).astype('float32'), X_te.values.reshape(-1, N_FEAT, 1).astype('float32')
    yt = to_categorical(le.transform(y_tr), nc)

    # CPU OPTIMIZATION 2: Stripped down CNN architecture
    mdl = Sequential([
        Conv1D(64, 3, activation='relu', padding='same', input_shape=(N_FEAT,1)),
        MaxPooling1D(2),
        Conv1D(32, 3, activation='relu', padding='same'),
        GlobalAveragePooling1D(),
        Dense(128, activation='relu'), 
        Dropout(0.3),
        Dense(nc,  activation='softmax')
    ])
    mdl.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    # Initialize the live chart with a unique name for each mode!
    chart_name = f"{mode.capitalize()}_1D_CNN"
    live_chart = LiveComparisonCallback(model_name=chart_name)

    mdl.fit(Xt, yt, epochs=50, batch_size=256, validation_split=0.15, verbose=1,
        callbacks=[
            EarlyStopping(patience=10, restore_best_weights=True),
            live_chart # This will now save a unique chart per mode
        ])
    
    preds = np.argmax(mdl.predict(Xe, verbose=0), axis=1)
    cnn_acc = float(np.mean(preds == le.transform(y_te)))
    mdl.save(os.path.join(MODELS_DIR, f'isl_{mode}_cnn.keras'))
    with open(os.path.join(MODELS_DIR, f'isl_{mode}_le.pkl'), 'wb') as f: pickle.dump(le, f)
    print(f"  ✔ CNN Accuracy: {cnn_acc*100:.1f}%")

# ── Dynamic Model Training (Bi-LSTM) ──────────────────────────


if __name__ == '__main__':
    print("\n╔════════════════════════════════════════════════════════╗")
    print("║  ISL TRANSLATOR — BATCH MODEL TRAINER (FAST CPU EDITION)   ║")
    print("╚════════════════════════════════════════════════════════╝")

    for mode in ["number", "alphabet", "static_word"]:
        train_static(mode)

    # train_lstm()

    print("\n🎉 ALL TRAINING COMPLETE! Models saved to /models/\n")
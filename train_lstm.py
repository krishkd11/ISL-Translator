import os, pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Dropout, BatchNormalization, GlobalAveragePooling1D, LSTM, Bidirectional, LayerNormalization, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt

class LiveComparisonCallback(tf.keras.callbacks.Callback):
    def __init__(self, model_name):
        super().__init__()
        self.model_name = model_name
        self.base_paper_acc = 0.81 # SignFlow baseline
        self.epochs_list = []
        self.val_acc_list = []
        self.train_acc_list = [] # Added to track total training accuracy
        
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

        self.ax.set_ylim([0, 1.15]) # Expanded to fit three labels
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

DATA_DIR = 'real_landmark_data'
VIDEO_DIR = 'video_landmark_data'
MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

def normalise_landmarks(flat):
    arr = np.array(flat, dtype=float).copy()
    for offset in [0, 63]:
        chunk = arr[offset:offset+63].reshape(21, 3)
        if np.sum(np.abs(chunk)) < 1e-6: continue
        chunk -= chunk[0].copy()
        scale = np.max(np.linalg.norm(chunk, axis=1))
        if scale > 1e-6: chunk /= scale
        arr[offset:offset+63] = chunk.flatten()
    return arr


print("\n========================================================")
print("⚙ PART 2: TRAINING DYNAMIC MODEL (FAST Bi-LSTM)")
print("========================================================")
vid_path = os.path.join(VIDEO_DIR, 'word_video.csv')
if os.path.exists(vid_path):
    df = pd.read_csv(vid_path)
    valid = df['label'].value_counts()
    df = df[df['label'].isin(valid[valid >= 2].index)]
    
    if len(df) >= 2:
        print(f"  > Labels: {df['label'].nunique()} | Base Recordings: {len(df)}")
        labels = df['label'].values
        sequences = df.drop('label', axis=1).values.astype(float)
        X_seq = sequences[:, :30*126].reshape(-1, 30, 126)
        
        X_norm = np.zeros_like(X_seq)
        for i, seq in enumerate(X_seq):
            for t, frame in enumerate(seq): X_norm[i, t] = normalise_landmarks(frame)

        le = LabelEncoder()
        y_enc = le.fit_transform(labels)
        nc = len(le.classes_)

        idx = np.random.permutation(len(X_norm))
        X_norm, y_enc = X_norm[idx], y_enc[idx]
        split = int(len(X_norm) * 0.80)
        X_tr, X_te, y_te = X_norm[:split], X_norm[split:], y_enc[split:]

        inp = Input(shape=(30, 126))
        x = Bidirectional(LSTM(64, return_sequences=False))(inp)
        x = LayerNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        out = Dense(nc, activation='softmax')(x)

        mdl = Model(inputs=inp, outputs=out)
        mdl.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Verbose=1 so you can see the progress of the video training!
        # Initialize the chart for the LSTM
        live_chart = LiveComparisonCallback(model_name="Dynamic_Word_Bi-LSTM")

        # Verbose=1 so you can see the progress of the video training!
        mdl.fit(X_tr, to_categorical(y_enc[:split], nc), epochs=50, batch_size=64, validation_split=0.15, verbose=1, 
                callbacks=[
                    EarlyStopping(patience=10, restore_best_weights=True),
                    live_chart # Added the live chart callback
                ])
        
        preds = np.argmax(mdl.predict(X_te, verbose=0), axis=1)
        mdl.save(os.path.join(MODELS_DIR, 'isl_word_lstm.keras'))
        with open(os.path.join(MODELS_DIR, 'isl_word_lstm_le.pkl'), 'wb') as f: pickle.dump(le, f)
        print(f"  ✔ LSTM Accuracy: {float(np.mean(preds == y_te))*100:.1f}%")
    else:
        print("  ⚠ Not enough valid recordings (Need at least 2 for a word). LSTM skipped.")
else:
    print("  ❌ No word_video.csv found. LSTM skipped.")

print("\n🎉 ALL TRAINING TASKS COMPLETE!\n")
import os, pickle, threading, webbrowser, time, math, csv, shutil, warnings, json
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS

# ── TensorFlow / Keras ───────────────────────────────────────
try:
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import (
        Conv1D, MaxPooling1D, Flatten, Dense, Dropout,
        BatchNormalization, LSTM, Bidirectional, TimeDistributed,
        GlobalAveragePooling1D, LayerNormalization, MultiHeadAttention,
        Input, Reshape
    )
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    from sklearn.preprocessing import LabelEncoder
    CNN_AVAILABLE = True
    print("  ✔  TensorFlow ready")
except Exception as e:
    CNN_AVAILABLE = False
    print(f"  ⚠  TF not available: {e}")

# ── Translation ───────────────────────────────────────────────
try:
    from googletrans import Translator
    translator = Translator()
    print("  ✔  Googletrans ready (fallback)")
except:
    translator = None
TRANSLATE_AVAILABLE = True

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR   = os.path.join(BASE_DIR, 'real_landmark_data')
VIDEO_DIR  = os.path.join(BASE_DIR, 'video_landmark_data')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(VIDEO_DIR,  exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

KEYFRAMES = 30
N_FEAT    = 126

# ── Hand requirements & Config ────────────────────────────────
HAND_REQUIREMENTS = {"A": 2, "B": 2, "D": 2, "E": 2, "F": 2, "G": 2, "H": 2,
    "J": 2, "K": 2, "M": 2, "N": 2, "P": 2, "Q": 2, "R": 2,
    "S": 2, "T": 2, "W": 2, "X": 2, "Y": 2, "Z": 2}

ALL_WORDS = [
    "Hello","Yes","No","I Love You","Help","Thank You","Sorry","Please",
    "Good","Bad","More","Finished","Again","Understand","Mother","Father",
    "Sister","Brother","Baby","Friend","Family","Person","Water","Food",
    "Sleep","Eat","Drink","Tired","Sick","Medicine","Toilet","Home",
    "Stop","Wait","Danger","Call","Police","Fire","Pain","Come",
    "Where","What","Who","When","Which","Why"
]
ALPHABET_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUMBER_LABELS   = [str(i) for i in range(10)]

_trans_cache = {}
def translate_word(word, lang):
    if lang in ("en-US","en-GB"): return word
    key = f"{word}_{lang}"
    if key in _trans_cache: return _trans_cache[key]

    lang_map = {
        "ta-IN":"ta","hi-IN":"hi","te-IN":"te","kn-IN":"kn",
        "ml-IN":"ml","mr-IN":"mr","bn-IN":"bn","gu-IN":"gu",
        "fr-FR":"fr","de-DE":"de","es-ES":"es","ar-SA":"ar",
        "ja-JP":"ja","zh-CN":"zh","ru-RU":"ru",
    }
    code = lang_map.get(lang, lang)

    if translator:
        try:
            r = translator.translate(word, dest=code)
            if r and r.text and r.text.lower() != word.lower():
                _trans_cache[key] = r.text
                return r.text
        except Exception as e: pass

    try:
        import urllib.request, urllib.parse, json as _json
        url = "https://api.mymemory.translated.net/get?q=" + urllib.parse.quote(word) + "&langpair=en|" + code
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = _json.loads(resp.read().decode())
            translated = data.get("responseData", {}).get("translatedText", "")
            if translated and translated.lower() != word.lower() and "INVALID" not in translated.upper():
                _trans_cache[key] = translated
                return translated
    except Exception as e: pass

    return word

# ── Data Saving & Utilities ───────────────────────────────────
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

def save_image_sample(landmarks, label, mode):
    path = os.path.join(DATA_DIR, f'{mode}_landmarks.csv')
    exists = os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if not exists: w.writerow([f"p_{i}" for i in range(len(landmarks))] + ["label"])
        w.writerow(list(landmarks) + [label])
    df = pd.read_csv(path)
    return int((df['label'].astype(str) == str(label)).sum())

def save_video_sample(frames, label, mode, fps=20, duration=5):
    frames_arr = np.array(frames)
    if len(frames_arr) >= KEYFRAMES:
        idx = np.linspace(0, len(frames_arr)-1, KEYFRAMES, dtype=int)
        sampled = frames_arr[idx]
    else:
        pad = np.tile(frames_arr[-1], (KEYFRAMES - len(frames_arr), 1))
        sampled = np.vstack([frames_arr, pad])
    flat = sampled.flatten()
    path = os.path.join(VIDEO_DIR, f'{mode}_video.csv')
    exists = os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if not exists: w.writerow([f"f_{i}" for i in range(len(flat))] + ["label"])
        w.writerow(list(flat) + [label])
    df = pd.read_csv(path)
    return int((df['label'].astype(str) == str(label)).sum())

def get_all_stats():
    stats = {}
    for mode in ["alphabet", "number", "word", "static_word"]:
        img_path = os.path.join(DATA_DIR, f'{mode}_landmarks.csv')
        vid_path = os.path.join(VIDEO_DIR, f'{mode}_video.csv')
        per_label = {}
        total = 0
        if os.path.exists(img_path):
            df = pd.read_csv(img_path)
            for label, cnt in df.groupby('label').size().items():
                per_label[str(label)] = int(cnt); total += int(cnt)
        if os.path.exists(vid_path):
            df = pd.read_csv(vid_path)
            for label, cnt in df.groupby('label').size().items():
                per_label[str(label)] = per_label.get(str(label), 0) + int(cnt)
                total += int(cnt)
        stats[mode] = {"total": total, "classes": len(per_label), "per_label": per_label}
    return stats

# ── Classifier ────────────────────────────────────────────────
class Classifier:
    def __init__(self):
        self.rf = {}; self.cnn = {}; self.le = {}; self.lstm = None; self.lstm_le = None
        self._cache = {}
        self._load()

    def _load(self):
        for mode in ["alphabet", "number", "static_word"]:
            p = os.path.join(MODELS_DIR, f'isl_{mode}_rf.pkl')
            if os.path.exists(p):
                with open(p, 'rb') as f: self.rf[mode] = pickle.load(f)
        if CNN_AVAILABLE:
            for mode in ["alphabet", "number", "static_word"]:
                cp = os.path.join(MODELS_DIR, f'isl_{mode}_cnn.keras')
                lp = os.path.join(MODELS_DIR, f'isl_{mode}_le.pkl')
                if os.path.exists(cp) and os.path.exists(lp):
                    try:
                        self.cnn[mode] = load_model(cp)
                        with open(lp,'rb') as f: self.le[mode]=pickle.load(f)
                    except: pass
            lp = os.path.join(MODELS_DIR, 'isl_word_lstm.keras')
            ep = os.path.join(MODELS_DIR, 'isl_word_lstm_le.pkl')
            if os.path.exists(lp) and os.path.exists(ep):
                try:
                    self.lstm = load_model(lp)
                    with open(ep,'rb') as f: self.lstm_le = pickle.load(f)
                except: pass

    # UPDATED PREDICTION FUNCTION
    def predict_static(self, landmarks, mode, engine='auto'):
        arr = np.array(landmarks, dtype=np.float32)

        if arr.size != N_FEAT:
            return {
                "label": "---",
                "confidence": 0.0,
                "engine": "none",
                "hands_required": 1
            }

        norm = normalise_landmarks(arr)

        if not np.all(np.isfinite(norm)) or np.sum(np.abs(norm)) < 1e-6:
            return {
                "label": "---",
                "confidence": 0.0,
                "engine": "none",
                "hands_required": 1
            }

        r = self._rf(norm, mode)
        c = self._cnn(norm, mode)

        if r is None and c is None:
            return {
                "label": "---",
                "confidence": 0.0,
                "engine": "none",
                "hands_required": 1
            }

        if r is None:
            result = c
        elif c is None:
            result = r
        elif c["confidence"] > r["confidence"]:
            result = c
        else:
            result = r

        result["hands_required"] = HAND_REQUIREMENTS.get(
            str(result.get("label", "---")), 1
        )
        return result

    def _rf(self, norm, mode):
        if mode not in self.rf: return None
        try:
            inp = pd.DataFrame([norm], columns=[f"p_{i}" for i in range(N_FEAT)])
            return {"label": str(self.rf[mode].predict(inp)[0]), "confidence": float(np.max(self.rf[mode].predict_proba(inp)[0])), "engine": "rf"}
        except: return None

    def _cnn(self, norm, mode):
        if mode not in self.cnn: return None
        try:
            probs = self.cnn[mode].predict(norm.astype('float32').reshape(1, N_FEAT, 1), verbose=0)[0]
            return {"label": str(self.le[mode].inverse_transform([np.argmax(probs)])[0]), "confidence": float(np.max(probs)), "engine": "cnn"}
        except: return None

    def predict_sequence(self, frames, num_hands=1):
        if self.lstm is None or self.lstm_le is None:
            return {"label":"---","confidence":0.0,"engine":"no_lstm", "error":"LSTM not trained"}

        frames_arr = np.array(frames)
        if len(frames_arr) == 0: return {"label":"---","confidence":0.0,"engine":"lstm"}

        if len(frames_arr) >= KEYFRAMES:
            idx = np.linspace(0, len(frames_arr)-1, KEYFRAMES, dtype=int)
            seq = frames_arr[idx]
        else:
            pad = np.tile(frames_arr[-1], (KEYFRAMES-len(frames_arr), 1))
            seq = np.vstack([frames_arr, pad])

        norm_seq = np.array([normalise_landmarks(f) for f in seq])
        probs = self.lstm.predict(norm_seq.astype('float32').reshape(1, KEYFRAMES, N_FEAT), verbose=0)[0]
        top_idx   = np.argmax(probs)
        top_label = self.lstm_le.inverse_transform([top_idx])[0]

        return {
            "label": top_label,
            "confidence": float(probs[top_idx]),
            "engine": "lstm",
            "hands_required": HAND_REQUIREMENTS.get(top_label, 1),
            "num_hands": num_hands,
        }

# ── FLASK APP ─────────────────────────────────────────────────
app_flask = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=BASE_DIR)
CORS(app_flask)
classifier = None

# --- PAGE ROUTES ---
@app_flask.route('/')
def route_realtime():
    return send_from_directory(TEMPLATES_DIR, 'realtime.html')

@app_flask.route('/upload')
def route_upload():
    return send_from_directory(TEMPLATES_DIR, 'upload.html')

# --- DATA COLLECTION API & PAGE ROUTE (This fixes the 405 error) ---
@app_flask.route('/collect', methods=['GET', 'POST'])
def route_collect():
    if request.method == 'GET':
        return send_from_directory(TEMPLATES_DIR, 'collect.html')

    if request.method == 'POST':
        d = request.json
        if not d or 'landmarks' not in d or 'label' not in d:
            return jsonify({"error":"Missing data"}), 400
        count = save_image_sample(d['landmarks'], d['label'], d.get('mode','alphabet'))
        return jsonify({"message":"Saved","count":count,"label":d['label']})

@app_flask.route('/collect_video', methods=['POST'])
def collect_video():
    d = request.json
    count = save_video_sample(d['frames'], d['label'], d.get('mode','word'))
    return jsonify({"message":"Saved","count":count,"label":d['label']})

@app_flask.route('/collect_stats', methods=['GET'])
def collect_stats():
    return jsonify(get_all_stats())

@app_flask.route('/hand_requirements', methods=['GET'])
def hand_requirements():
    return jsonify(HAND_REQUIREMENTS)

@app_flask.route('/delete_label', methods=['POST'])
def delete_label():
    d = request.json or {}
    mode = d.get('mode'); label = d.get('label')
    if mode and label:
        p1 = os.path.join(DATA_DIR, f'{mode}_landmarks.csv')
        p2 = os.path.join(VIDEO_DIR, f'{mode}_video.csv')
        for path in [p1, p2]:
            if os.path.exists(path):
                df = pd.read_csv(path)
                df = df[df['label'].astype(str) != str(label)]
                df.to_csv(path, index=False)
    return jsonify({"message": f"Deleted {label}"})

@app_flask.route('/delete_real', methods=['POST'])
def delete_real():
    mode = (request.json or {}).get('mode')
    if mode:
        for path in [os.path.join(DATA_DIR,f'{mode}_landmarks.csv'), os.path.join(VIDEO_DIR,f'{mode}_video.csv')]:
            if os.path.exists(path): os.remove(path)
    else:
        if os.path.exists(DATA_DIR): shutil.rmtree(DATA_DIR); os.makedirs(DATA_DIR)
        if os.path.exists(VIDEO_DIR): shutil.rmtree(VIDEO_DIR); os.makedirs(VIDEO_DIR)
    return jsonify({"message":"Deleted"})

# --- PREDICTION ROUTES ---
@app_flask.route('/predict', methods=['POST'])
def predict():
    return jsonify(classifier.predict_static(request.json['landmarks'], request.json.get('mode','alphabet'), request.json.get('engine','auto')))

@app_flask.route('/predict_sequence', methods=['POST'])
def predict_sequence():
    return jsonify(classifier.predict_sequence(request.json['frames'], request.json.get('num_hands', 1)))

@app_flask.route('/make_sentence', methods=['POST'])
def make_sentence():
    d = request.json
    raw_words = d.get('words', '')
    lang = d.get('lang', 'en-US')

    try:
        import requests
        clean_words = raw_words.replace(' .', '').replace('.', '')
        url = "http://127.0.0.1:1234/v1/chat/completions"
        data = {
            "messages": [
                {"role": "system", "content": "You are a translator. Convert the given keywords into one simple, grammatically correct English sentence. Do not add extra explanations. Output ONLY the sentence."},
                {"role": "user", "content": f"Keywords: '{clean_words}'"}
            ],
            "temperature": 0.1, "max_tokens": 50
        }
        headers = {'Content-Type': 'application/json'}
        response = requests.post(url, json=data, headers=headers, timeout=10)

        if response.status_code == 200:
            english_sentence = response.json()['choices'][0]['message']['content'].strip().replace('"', '').replace("'", "")
        else:
            english_sentence = f"LM Studio Error: Check Terminal"
    except Exception as e:
        english_sentence = f"Start LM Studio Server!"

    translated_sentence = translate_word(english_sentence, lang)
    return jsonify({"english_sentence": english_sentence, "translated_sentence": translated_sentence})

@app_flask.route('/translate', methods=['POST'])
def translate():
    return jsonify({"original":request.json['word'], "translated":translate_word(request.json['word'],request.json.get('lang','en-US'))})

@app_flask.route('/status', methods=['GET'])
def status():
    return jsonify({
        "status":"online",
        "lstm_ready": classifier.lstm is not None,
        "rf_models":list(classifier.rf.keys()),
        "hand_requirements":HAND_REQUIREMENTS
    })

if __name__ == '__main__':
    print("\n╔══════════════════════════════════════════╗")
    print("║  ISL TRANSLATOR — UNIFIED SYSTEM ENGINE      ║")
    print("╚══════════════════════════════════════════╝\n")

    classifier = Classifier()
    threading.Thread(target=lambda:(time.sleep(1.5), webbrowser.open('http://127.0.0.1:5000')), daemon=True).start()
    print("\n  🚀 Real-Time Webcam: http://127.0.0.1:5000")
    print("  📁 Dataset Tester:   http://127.0.0.1:5000/upload")
    print("  📷 Collect Data:     http://127.0.0.1:5000/collect\n")
    app_flask.run(debug=False, port=5000, use_reloader=False, threaded=True)

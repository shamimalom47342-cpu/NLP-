"""
Custom Multimodal NLP Model - Web Interface
Flask-based web application for ASR, Translation, and Emotion Detection
"""

from flask import Flask, render_template, request, jsonify
import pickle
from pathlib import Path
from collections import defaultdict
import json

app = Flask(__name__)

# Load models on startup
try:
    model_dir = Path('multimodal_model_output')
    
    with open(model_dir / 'asr_model.pkl', 'rb') as f:
        asr_model = pickle.load(f)
    
    with open(model_dir / 'translation_model.pkl', 'rb') as f:
        translation_model = pickle.load(f)
    
    with open(model_dir / 'emotion_model.pkl', 'rb') as f:
        emotion_patterns = pickle.load(f)
    
    models_loaded = True
except Exception as e:
    models_loaded = False
    error_msg = str(e)


def translate_text(text, char_map):
    """Translate text using character mapping"""
    result = ""
    for char in text:
        if char in char_map:
            result += max(char_map[char], key=char_map[char].get)
        else:
            result += char
    return result


def detect_emotion(text, patterns):
    """Detect emotion from text"""
    words = text.lower().split()
    emotion_scores = defaultdict(int)
    
    for word in words:
        if word in patterns:
            for emotion, count in patterns[word].items():
                emotion_scores[emotion] += count
    
    emotions = ['neutral', 'happy', 'sad', 'angry']
    
    if emotion_scores:
        emotion = max(emotion_scores, key=emotion_scores.get)
        total = sum(emotion_scores.values())
        confidence = (emotion_scores[emotion] / total * 100)
    else:
        emotion = 'neutral'
        confidence = 50.0
    
    emotion_dist = {}
    total = sum(emotion_scores.values()) if emotion_scores else 1
    for emo in emotions:
        emotion_dist[emo] = (emotion_scores[emo] / total * 100) if total > 0 else 25
    
    return emotion, confidence, emotion_dist


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html', models_loaded=models_loaded)


@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500
    
    try:
        data = request.json
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # ASR
        asr_result = asr_model.get(text, text)
        
        # Translation
        trans_result = translate_text(text, translation_model)
        
        # Emotion
        emotion, confidence, emotion_dist = detect_emotion(text, emotion_patterns)
        
        return jsonify({
            'success': True,
            'input': text,
            'asr': asr_result,
            'translation': trans_result,
            'emotion': {
                'label': emotion,
                'confidence': round(confidence, 2),
                'all_emotions': {k: round(v, 2) for k, v in emotion_dist.items()}
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """API endpoint for model status"""
    return jsonify({
        'models_loaded': models_loaded,
        'components': ['ASR', 'Translation', 'Emotion Detection'],
        'emotions': ['neutral', 'happy', 'sad', 'angry']
    })


@app.route('/api/graph-data', methods=['GET'])
def graph_data():
    """Return summary data for frontend graphs (emotion distribution / metrics)"""
    results_path = Path('multimodal_model_output') / 'results.json'
    data = {}
    if results_path.exists():
        try:
            with open(results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            data = {}

    # Normalize emotion counts
    emotion_counts = data.get('emotion_counts') or data.get('emotion_distribution') or {}

    # Fallback: derive rough counts from loaded emotion patterns if available
    if not emotion_counts and models_loaded:
        try:
            counts = {}
            for word, mapping in emotion_patterns.items():
                for emo, c in mapping.items():
                    counts[emo] = counts.get(emo, 0) + c
            emotion_counts = counts
        except Exception:
            emotion_counts = {}

    # Final fallback: default equal small counts so chart can render
    if not emotion_counts:
        emotion_counts = {'neutral': 1, 'happy': 1, 'sad': 1, 'angry': 1}

    metrics = data.get('metrics', {}) if isinstance(data.get('metrics', {}), dict) else data
    # If the file contains top-level metrics (like emotion_accuracy), return the whole file as metrics
    if not metrics and isinstance(data, dict):
        metrics = data

    return jsonify({
        'emotion_counts': emotion_counts,
        'metrics': metrics
    })


if __name__ == '__main__':
    print("\n" + "="*70)
    print("CUSTOM MULTIMODAL NLP MODEL - WEB INTERFACE")
    print("="*70)
    print(f"\nModels Loaded: {models_loaded}")
    if not models_loaded:
        print(f"Error: {error_msg}")
    print("\n[INFO] Starting Flask server...")
    print("[INFO] Open your browser to: http://localhost:5000")
    print("\n" + "="*70 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)

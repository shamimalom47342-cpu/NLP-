"""
Multimodal Model Inference Script
Loads trained models and performs inference for:
- Speech-to-Text (ASR)
- Translation
- Emotion Detection
"""

import pickle
import numpy as np
import os
from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model


class MultimodalModelInference:
    """Perform inference using trained multimodal models"""
    
    def __init__(self, model_dir='multimodal_model_output'):
        """Initialize inference engine"""
        self.model_dir = Path(model_dir)
        
        # Check if models exist
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        print("🚀 Loading trained models and tokenizers...")
        
        # Load models
        self.asr_model = load_model(str(self.model_dir / 'asr_model.h5'))
        self.translation_model = load_model(str(self.model_dir / 'translation_model.h5'))
        self.emotion_model = load_model(str(self.model_dir / 'emotion_model.h5'))
        
        # Load tokenizers
        with open(str(self.model_dir / 'input_tokenizer.pkl'), 'rb') as f:
            self.input_tokenizer = pickle.load(f)
        
        with open(str(self.model_dir / 'output_tokenizer.pkl'), 'rb') as f:
            self.output_tokenizer = pickle.load(f)
        
        # Load emotion encoder
        with open(str(self.model_dir / 'emotion_encoder.pkl'), 'rb') as f:
            self.emotion_encoder = pickle.load(f)
        
        self.emotion_labels = self.emotion_encoder.classes_
        self.max_seq_length = 30
        
        print("✓ All models and tokenizers loaded successfully!\n")
    
    def prepare_text(self, text):
        """Prepare text for inference"""
        sequences = self.input_tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequences, maxlen=self.max_seq_length, padding='post')
        return padded
    
    def perform_asr(self, text):
        """Perform Automatic Speech Recognition"""
        prepared_text = self.prepare_text(text)
        predictions = self.asr_model.predict(prepared_text, verbose=0)
        
        # Convert predictions to text
        pred_seq = np.argmax(predictions[0], axis=-1)
        reverse_word_index = {v: k for k, v in self.output_tokenizer.word_index.items()}
        
        transcribed = []
        for idx in pred_seq:
            if idx > 0 and idx in reverse_word_index:
                transcribed.append(reverse_word_index[idx])
        
        return ' '.join(transcribed) if transcribed else "[ASR: Unable to transcribe]"
    
    def perform_translation(self, text):
        """Perform neural machine translation"""
        prepared_text = self.prepare_text(text)
        
        # For translation, we need both input and output sequences
        predictions = self.translation_model.predict([prepared_text, prepared_text], verbose=0)
        
        # Convert predictions to text
        pred_seq = np.argmax(predictions[0], axis=-1)
        reverse_word_index = {v: k for k, v in self.output_tokenizer.word_index.items()}
        
        translated = []
        for idx in pred_seq:
            if idx > 0 and idx in reverse_word_index:
                translated.append(reverse_word_index[idx])
        
        return ' '.join(translated) if translated else "[TRANSLATION: Unable to translate]"
    
    def detect_emotion(self, text):
        """Detect emotion in text"""
        prepared_text = self.prepare_text(text)
        predictions = self.emotion_model.predict(prepared_text, verbose=0)
        
        emotion_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][emotion_idx]) * 100
        emotion = self.emotion_labels[emotion_idx]
        
        return {
            'emotion': emotion,
            'confidence': confidence,
            'all_predictions': {
                self.emotion_labels[i]: float(predictions[0][i]) * 100
                for i in range(len(self.emotion_labels))
            }
        }
    
    def process_text(self, text):
        """Process text through all three components"""
        print(f"\n{'='*70}")
        print(f"Input Text: {text}")
        print(f"{'='*70}")
        
        # ASR
        print("\n🎤 Speech Recognition (ASR):")
        asr_result = self.perform_asr(text)
        print(f"   Result: {asr_result}")
        
        # Translation
        print("\n🌍 Translation:")
        trans_result = self.perform_translation(text)
        print(f"   Result: {trans_result}")
        
        # Emotion
        print("\n😊 Emotion Detection:")
        emotion_result = self.detect_emotion(text)
        print(f"   Emotion: {emotion_result['emotion'].upper()}")
        print(f"   Confidence: {emotion_result['confidence']:.2f}%")
        print(f"   All emotions:")
        for emotion, score in emotion_result['all_predictions'].items():
            print(f"     - {emotion}: {score:.2f}%")
        
        print(f"\n{'='*70}\n")
        
        return {
            'input': text,
            'asr': asr_result,
            'translation': trans_result,
            'emotion': emotion_result
        }
    
    def batch_process(self, texts):
        """Process multiple texts"""
        results = []
        for text in texts:
            result = self.process_text(text)
            results.append(result)
        return results


def main():
    """Main inference demonstration"""
    print("\n" + "="*70)
    print("MULTIMODAL MODEL INFERENCE - DEMONSTRATION")
    print("="*70)
    
    try:
        # Initialize inference engine
        inference = MultimodalModelInference()
        
        # Example test sentences (in Assamese)
        test_sentences = [
            "মোৰ নাম কোনো",  # My name is ...
            "আপনি কেনেকে আছেন?",  # How are you?
            "এটি এক সুন্দৰ দিন",  # It's a beautiful day
        ]
        
        print("\n🔍 Processing test sentences...\n")
        
        results = inference.batch_process(test_sentences)
        
        print("\n" + "="*70)
        print("✓ Inference completed successfully!")
        print("="*70)
        
        # Summary statistics
        print(f"\nProcessed {len(results)} samples")
        print("Each sample includes:")
        print("  ✓ ASR (Speech Recognition)")
        print("  ✓ Translation")
        print("  ✓ Emotion Detection")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

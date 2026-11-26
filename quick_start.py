"""
Quick Start Guide - Simplified Training Script
Use this for faster testing and understanding the pipeline
"""

import pandas as pd
import numpy as np
from sklearn.train_test_split import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, RepeatVector, TimeDistributed
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


def quick_start_tutorial():
    """
    Quick start tutorial for Assamese chatbot training.
    Simplified version for understanding the pipeline.
    """
    
    print("\n" + "="*70)
    print("ASSAMESE CHATBOT - QUICK START TUTORIAL")
    print("="*70)
    
    # Step 1: Load Data
    print("\n📖 STEP 1: LOADING DATA")
    print("-" * 70)
    dataset_path = r"C:\Users\shami\Downloads\assamese_chatbot_dataset_6000lines.csv"
    df = pd.read_csv(dataset_path, encoding='utf-8')
    print(f"✓ Dataset loaded: {df.shape[0]} samples")
    print(f"  Columns: {list(df.columns)}")
    print(f"\nSample:")
    print(f"  Input:  {df.iloc[0]['input']}")
    print(f"  Output: {df.iloc[0]['output']}")
    
    # Step 2: Preprocess Data
    print("\n🔄 STEP 2: PREPROCESSING DATA")
    print("-" * 70)
    
    # Remove IDs from input
    df['input_clean'] = df['input'].apply(lambda x: str(x).rsplit('(', 1)[0].strip())
    df = df.dropna()
    print(f"✓ Data cleaned: {df.shape[0]} samples remaining")
    
    # Tokenize
    max_vocab_size = 5000
    max_length = 30
    
    input_tokenizer = Tokenizer(num_words=max_vocab_size, oov_token="<OOV>")
    input_tokenizer.fit_on_texts(df['input_clean'].values)
    X = pad_sequences(
        input_tokenizer.texts_to_sequences(df['input_clean'].values),
        maxlen=max_length, padding='post'
    )
    
    output_tokenizer = Tokenizer(num_words=max_vocab_size, oov_token="<OOV>")
    output_tokenizer.fit_on_texts(df['output'].values)
    Y = pad_sequences(
        output_tokenizer.texts_to_sequences(df['output'].values),
        maxlen=max_length, padding='post'
    )
    
    print(f"✓ Input shape: {X.shape}")
    print(f"✓ Output shape: {Y.shape}")
    print(f"✓ Input vocab size: {len(input_tokenizer.word_index) + 1}")
    print(f"✓ Output vocab size: {len(output_tokenizer.word_index) + 1}")
    
    # Step 3: Split Data
    print("\n✂️  STEP 3: SPLITTING DATA")
    print("-" * 70)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    
    # Step 4: Build Model
    print("\n🏗️  STEP 4: BUILDING MODEL")
    print("-" * 70)
    
    vocab_input = len(input_tokenizer.word_index) + 1
    vocab_output = len(output_tokenizer.word_index) + 1
    embedding_dim = 128
    lstm_units = 256
    
    model = Sequential([
        Embedding(vocab_input, embedding_dim, input_length=max_length, name="encoder_embedding"),
        LSTM(lstm_units, return_sequences=False, name="encoder_lstm"),
        RepeatVector(max_length, name="repeat"),
        LSTM(lstm_units, return_sequences=True, name="decoder_lstm"),
        TimeDistributed(Dense(vocab_output, activation='softmax'), name="decoder_output")
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✓ Model architecture:")
    model.summary()
    
    # Step 5: Train Model
    print("\n🚀 STEP 5: TRAINING MODEL")
    print("-" * 70)
    print("⏳ This may take 10-20 minutes...\n")
    
    history = model.fit(
        X_train, np.expand_dims(Y_train, -1),
        epochs=30,  # Reduced for quick start
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )
    
    # Step 6: Evaluate Model
    print("\n📊 STEP 6: EVALUATING MODEL")
    print("-" * 70)
    
    test_loss, test_accuracy = model.evaluate(X_test, np.expand_dims(Y_test, -1), verbose=0)
    print(f"✓ Test Loss: {test_loss:.4f}")
    print(f"✓ Test Accuracy: {test_accuracy:.4f}")
    
    # Step 7: Visualize Training
    print("\n📈 STEP 7: VISUALIZING RESULTS")
    print("-" * 70)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_start_training.png', dpi=300, bbox_inches='tight')
    print("✓ Training visualization saved: quick_start_training.png")
    
    # Step 8: Make Predictions
    print("\n🤖 STEP 8: MAKING PREDICTIONS")
    print("-" * 70)
    
    sample_inputs = [
        "আপোনাৰ নাম কি?",
        "মই সুখী অনুভৱ কৰিছো",
        "মোক মনোবল দিয়ক"
    ]
    
    reverse_output_map = {v: k for k, v in output_tokenizer.word_index.items()}
    
    for user_input in sample_inputs:
        # Preprocess input
        input_seq = input_tokenizer.texts_to_sequences([user_input])
        input_seq = pad_sequences(input_seq, maxlen=max_length, padding='post')
        
        # Get prediction
        prediction = model.predict(input_seq, verbose=0)
        predicted_ids = np.argmax(prediction[0], axis=1)
        
        # Convert to text
        response_words = [reverse_output_map.get(idx, '') for idx in predicted_ids if idx > 0]
        response = ' '.join(response_words)
        
        print(f"\n👤 Input:  {user_input}")
        print(f"🤖 Output: {response if response else 'No response generated'}")
    
    print("\n" + "="*70)
    print("✓ QUICK START TUTORIAL COMPLETED!")
    print("="*70)
    print("\n📝 Next Steps:")
    print("  1. Review PROJECT_REPORT.md for detailed documentation")
    print("  2. Run 'python chatbot_model.py' for full training with all features")
    print("  3. Run 'python chatbot_inference.py' for interactive chatbot")
    print("="*70)


if __name__ == "__main__":
    quick_start_tutorial()

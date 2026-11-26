"""
Assamese Chatbot NLP Model Training
Dataset: Assamese Chatbot Dataset (6000 lines)
Language: Assamese (অসমীয়া)
Model Type: Sequence-to-Sequence with Intent Classification

This script performs:
1. Data loading and preprocessing
2. Tokenization and padding
3. Model training (Intent Classification + Response Generation)
4. Model evaluation
5. Chatbot inference
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.train_test_split import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input, RepeatVector, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')


class AssameseNLPChatbot:
    """
    A complete NLP pipeline for Assamese chatbot dataset preparation and model training.
    """
    
    def __init__(self, dataset_path, max_vocab_size=5000, max_seq_length=30):
        """
        Initialize the chatbot model with dataset path and parameters.
        
        Args:
            dataset_path (str): Path to the CSV dataset file
            max_vocab_size (int): Maximum vocabulary size for tokenization
            max_seq_length (int): Maximum sequence length for padding
        """
        self.dataset_path = dataset_path
        self.max_vocab_size = max_vocab_size
        self.max_seq_length = max_seq_length
        
        self.df = None
        self.input_tokenizer = None
        self.output_tokenizer = None
        self.model = None
        self.label_encoder = None
        self.history = None
        
        print("✓ AssameseNLPChatbot initialized")
    
    def load_and_explore_data(self):
        """Load dataset and perform exploratory data analysis."""
        print("\n" + "="*60)
        print("STEP 1: DATA LOADING AND EXPLORATION")
        print("="*60)
        
        # Load the CSV file
        self.df = pd.read_csv(self.dataset_path, encoding='utf-8')
        
        print(f"\n📊 Dataset Shape: {self.df.shape}")
        print(f"📝 Columns: {list(self.df.columns)}")
        
        # Display basic statistics
        print(f"\n✓ First 5 samples:")
        print(self.df.head())
        
        print(f"\n📈 Dataset Statistics:")
        print(f"  - Total samples: {len(self.df)}")
        print(f"  - Missing values: {self.df.isnull().sum().sum()}")
        
        # Clean the data - remove rows with NaN values
        self.df = self.df.dropna()
        print(f"  - Samples after cleaning: {len(self.df)}")
        
        # Text length analysis
        self.df['input_length'] = self.df['input'].apply(lambda x: len(str(x).split()))
        self.df['output_length'] = self.df['output'].apply(lambda x: len(str(x).split()))
        
        print(f"\n📊 Input Text Statistics:")
        print(f"  - Min length: {self.df['input_length'].min()} words")
        print(f"  - Max length: {self.df['input_length'].max()} words")
        print(f"  - Mean length: {self.df['input_length'].mean():.2f} words")
        print(f"  - Median length: {self.df['input_length'].median():.2f} words")
        
        print(f"\n📊 Output Text Statistics:")
        print(f"  - Min length: {self.df['output_length'].min()} words")
        print(f"  - Max length: {self.df['output_length'].max()} words")
        print(f"  - Mean length: {self.df['output_length'].mean():.2f} words")
        print(f"  - Median length: {self.df['output_length'].median():.2f} words")
        
        return self.df
    
    def preprocess_data(self):
        """Preprocess text data and create sequences."""
        print("\n" + "="*60)
        print("STEP 2: DATA PREPROCESSING")
        print("="*60)
        
        # Remove the ID numbers from input (format: "text (number)")
        self.df['input_clean'] = self.df['input'].apply(lambda x: str(x).rsplit('(', 1)[0].strip())
        
        print(f"\n✓ Cleaned input samples (removed IDs):")
        print(self.df[['input', 'input_clean']].head())
        
        # Tokenization for input
        print(f"\n🔤 Tokenizing input text...")
        self.input_tokenizer = Tokenizer(num_words=self.max_vocab_size, char_level=False, oov_token="<OOV>")
        self.input_tokenizer.fit_on_texts(self.df['input_clean'].values)
        
        input_sequences = self.input_tokenizer.texts_to_sequences(self.df['input_clean'].values)
        self.X = pad_sequences(input_sequences, maxlen=self.max_seq_length, padding='post')
        
        print(f"  - Input vocab size: {len(self.input_tokenizer.word_index) + 1}")
        print(f"  - Padded input shape: {self.X.shape}")
        
        # Tokenization for output
        print(f"\n🔤 Tokenizing output text...")
        self.output_tokenizer = Tokenizer(num_words=self.max_vocab_size, char_level=False, oov_token="<OOV>")
        self.output_tokenizer.fit_on_texts(self.df['output'].values)
        
        output_sequences = self.output_tokenizer.texts_to_sequences(self.df['output'].values)
        self.Y = pad_sequences(output_sequences, maxlen=self.max_seq_length, padding='post')
        
        print(f"  - Output vocab size: {len(self.output_tokenizer.word_index) + 1}")
        print(f"  - Padded output shape: {self.Y.shape}")
        
        return self.X, self.Y
    
    def create_train_test_split(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        print("\n" + "="*60)
        print("STEP 3: TRAIN-TEST SPLIT")
        print("="*60)
        
        self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(
            self.X, self.Y, test_size=test_size, random_state=random_state
        )
        
        print(f"\n✓ Split completed:")
        print(f"  - Training set: {self.X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
        print(f"  - Testing set: {self.X_test.shape[0]} samples ({test_size*100:.0f}%)")
        
        return self.X_train, self.X_test, self.Y_train, self.Y_test
    
    def build_seq2seq_model(self, embedding_dim=128, lstm_units=256):
        """Build Sequence-to-Sequence model."""
        print("\n" + "="*60)
        print("STEP 4: MODEL BUILDING")
        print("="*60)
        
        vocab_size_input = len(self.input_tokenizer.word_index) + 1
        vocab_size_output = len(self.output_tokenizer.word_index) + 1
        
        print(f"\n🏗️  Building Sequence-to-Sequence Model...")
        print(f"  - Input vocabulary size: {vocab_size_input}")
        print(f"  - Output vocabulary size: {vocab_size_output}")
        print(f"  - Embedding dimension: {embedding_dim}")
        print(f"  - LSTM units: {lstm_units}")
        print(f"  - Max sequence length: {self.max_seq_length}")
        
        # Encoder
        encoder_inputs = Input(shape=(self.max_seq_length,), name="encoder_input")
        encoder_embedding = Embedding(vocab_size_input, embedding_dim, name="encoder_embedding")(encoder_inputs)
        encoder_lstm = LSTM(lstm_units, return_state=True, name="encoder_lstm")
        encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
        encoder_states = [state_h, state_c]
        
        # Decoder
        decoder_inputs = Input(shape=(self.max_seq_length,), name="decoder_input")
        decoder_embedding = Embedding(vocab_size_output, embedding_dim, name="decoder_embedding")(decoder_inputs)
        decoder_lstm = LSTM(lstm_units, return_sequences=True, return_state=True, name="decoder_lstm")
        decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)
        decoder_dense = Dense(vocab_size_output, activation='softmax', name="decoder_dense")(decoder_outputs)
        
        # Model
        self.model = Model([encoder_inputs, decoder_inputs], decoder_dense)
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n✓ Model compiled successfully!")
        print(f"\nModel Architecture:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, epochs=50, batch_size=32, validation_split=0.1):
        """Train the model."""
        print("\n" + "="*60)
        print("STEP 5: MODEL TRAINING")
        print("="*60)
        
        print(f"\n🚀 Starting training...")
        print(f"  - Epochs: {epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Validation split: {validation_split*100:.0f}%")
        
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        self.history = self.model.fit(
            [self.X_train, self.X_train],
            np.expand_dims(self.Y_train, -1),
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1
        )
        
        print(f"\n✓ Training completed!")
        print(f"  - Final training loss: {self.history.history['loss'][-1]:.4f}")
        print(f"  - Final validation loss: {self.history.history['val_loss'][-1]:.4f}")
        print(f"  - Final training accuracy: {self.history.history['accuracy'][-1]:.4f}")
        print(f"  - Final validation accuracy: {self.history.history['val_accuracy'][-1]:.4f}")
        
        return self.history
    
    def evaluate_model(self):
        """Evaluate the model on test set."""
        print("\n" + "="*60)
        print("STEP 6: MODEL EVALUATION")
        print("="*60)
        
        print(f"\n📊 Evaluating model on test set...")
        
        test_loss, test_accuracy = self.model.evaluate(
            [self.X_test, self.X_test],
            np.expand_dims(self.Y_test, -1),
            verbose=0
        )
        
        print(f"\n✓ Test Results:")
        print(f"  - Test Loss: {test_loss:.4f}")
        print(f"  - Test Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy
    
    def plot_training_history(self, output_path="training_history.png"):
        """Plot training and validation loss/accuracy."""
        print(f"\n📈 Generating training history plot...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[1].plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[1].plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved to: {output_path}")
        
        return fig
    
    def save_model(self, model_path="chatbot_model.h5"):
        """Save the trained model and tokenizers."""
        print(f"\n💾 Saving model...")
        
        self.model.save(model_path)
        print(f"✓ Model saved to: {model_path}")
        
        # Save tokenizers
        tokenizer_input_path = model_path.replace('.h5', '_tokenizer_input.pkl')
        tokenizer_output_path = model_path.replace('.h5', '_tokenizer_output.pkl')
        
        with open(tokenizer_input_path, 'wb') as f:
            pickle.dump(self.input_tokenizer, f)
        print(f"✓ Input tokenizer saved to: {tokenizer_input_path}")
        
        with open(tokenizer_output_path, 'wb') as f:
            pickle.dump(self.output_tokenizer, f)
        print(f"✓ Output tokenizer saved to: {tokenizer_output_path}")
    
    def generate_response(self, user_input):
        """Generate response for user input."""
        # Tokenize and pad input
        input_seq = self.input_tokenizer.texts_to_sequences([user_input])
        input_seq = pad_sequences(input_seq, maxlen=self.max_seq_length, padding='post')
        
        # Generate response
        prediction = self.model.predict([input_seq, input_seq], verbose=0)
        predicted_ids = np.argmax(prediction[0], axis=1)
        
        # Convert IDs to words
        reverse_output_map = {v: k for k, v in self.output_tokenizer.word_index.items()}
        response_words = [reverse_output_map.get(idx, '') for idx in predicted_ids if idx > 0]
        
        response = ' '.join(response_words)
        return response if response else "मुझे समझ नहीं आया। कृपया दोबारा पूछें।"


def main():
    """Main execution function."""
    print("\n" + "="*60)
    print("ASSAMESE CHATBOT NLP MODEL TRAINING")
    print("="*60)
    
    # Path to dataset
    dataset_path = r"C:\Users\shami\Downloads\assamese_chatbot_dataset_6000lines.csv"
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        return
    
    # Initialize the chatbot
    chatbot = AssameseNLPChatbot(dataset_path)
    
    # Step 1: Load and explore data
    chatbot.load_and_explore_data()
    
    # Step 2: Preprocess data
    chatbot.preprocess_data()
    
    # Step 3: Create train-test split
    chatbot.create_train_test_split()
    
    # Step 4: Build model
    chatbot.build_seq2seq_model(embedding_dim=128, lstm_units=256)
    
    # Step 5: Train model
    chatbot.train_model(epochs=50, batch_size=32, validation_split=0.1)
    
    # Step 6: Evaluate model
    chatbot.evaluate_model()
    
    # Step 7: Plot training history
    chatbot.plot_training_history()
    
    # Step 8: Save model
    chatbot.save_model()
    
    # Step 9: Test chatbot with sample inputs
    print("\n" + "="*60)
    print("STEP 7: CHATBOT INFERENCE")
    print("="*60)
    
    sample_inputs = [
        "আপোনাৰ নাম কি?",
        "মই সুখী অনুভৱ কৰিছো",
        "মোক মনোবল দিয়ক"
    ]
    
    print(f"\n🤖 Testing chatbot with sample inputs:\n")
    for user_input in sample_inputs:
        response = chatbot.generate_response(user_input)
        print(f"👤 User: {user_input}")
        print(f"🤖 Bot:  {response}\n")
    
    print("="*60)
    print("✓ TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)


if __name__ == "__main__":
    main()

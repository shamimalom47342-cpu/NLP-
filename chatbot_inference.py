"""
Inference script for the trained Assamese Chatbot model.
Use this script to interact with the trained chatbot after training is complete.
"""

import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class ChatbotInference:
    """Handle inference with the trained chatbot model."""
    
    def __init__(self, model_path="chatbot_model.h5", 
                 input_tokenizer_path="chatbot_model_tokenizer_input.pkl",
                 output_tokenizer_path="chatbot_model_tokenizer_output.pkl",
                 max_seq_length=30):
        """
        Initialize chatbot inference engine.
        
        Args:
            model_path (str): Path to trained model
            input_tokenizer_path (str): Path to input tokenizer
            output_tokenizer_path (str): Path to output tokenizer
            max_seq_length (int): Maximum sequence length
        """
        print("🔄 Loading model and tokenizers...")
        
        try:
            self.model = load_model(model_path)
            print(f"✓ Model loaded from: {model_path}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return
        
        try:
            with open(input_tokenizer_path, 'rb') as f:
                self.input_tokenizer = pickle.load(f)
            print(f"✓ Input tokenizer loaded")
        except Exception as e:
            print(f"❌ Error loading input tokenizer: {e}")
            return
        
        try:
            with open(output_tokenizer_path, 'rb') as f:
                self.output_tokenizer = pickle.load(f)
            print(f"✓ Output tokenizer loaded")
        except Exception as e:
            print(f"❌ Error loading output tokenizer: {e}")
            return
        
        self.max_seq_length = max_seq_length
        print(f"\n✓ Chatbot ready for inference!")
    
    def generate_response(self, user_input):
        """
        Generate chatbot response for user input.
        
        Args:
            user_input (str): User query in Assamese
            
        Returns:
            str: Chatbot response
        """
        # Tokenize and pad input
        input_seq = self.input_tokenizer.texts_to_sequences([user_input])
        input_seq = pad_sequences(input_seq, maxlen=self.max_seq_length, padding='post')
        
        # Generate prediction
        prediction = self.model.predict([input_seq, input_seq], verbose=0)
        
        # Get token indices with highest probability
        predicted_ids = np.argmax(prediction[0], axis=1)
        
        # Convert indices back to words
        reverse_output_map = {v: k for k, v in self.output_tokenizer.word_index.items()}
        response_words = [reverse_output_map.get(idx, '') for idx in predicted_ids if idx > 0]
        
        # Join words into response
        response = ' '.join(response_words)
        
        return response if response else "माफ़ी चाहता हूँ, मुझे समझ नहीं आया।"
    
    def chat_interactive(self):
        """Start interactive chatbot session."""
        print("\n" + "="*60)
        print("ASSAMESE CHATBOT - INTERACTIVE MODE")
        print("="*60)
        print("\nType 'quit' or 'exit' to end the conversation.\n")
        
        while True:
            user_input = input("👤 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n🤖 Bot: अलविदा! (Goodbye!)")
                break
            
            if not user_input:
                print("🤖 Bot: कृपया कुछ कहें। (Please say something.)\n")
                continue
            
            response = self.generate_response(user_input)
            print(f"🤖 Bot: {response}\n")


def main():
    """Main inference function."""
    
    # Initialize chatbot
    chatbot = ChatbotInference()
    
    # Test with example inputs
    print("\n" + "="*60)
    print("TESTING WITH SAMPLE INPUTS")
    print("="*60)
    
    sample_inputs = [
        "আপোনাৰ নাম কি?",
        "মই সুখী অনুভৱ কৰিছো",
        "মোক মনোবল দিয়ক",
        "আজিৰ খবৰ কি?"
    ]
    
    print()
    for user_input in sample_inputs:
        response = chatbot.generate_response(user_input)
        print(f"👤 You: {user_input}")
        print(f"🤖 Bot: {response}\n")
    
    # Start interactive session
    print("\n" + "="*60)
    print("STARTING INTERACTIVE SESSION")
    print("="*60)
    
    chatbot.chat_interactive()


if __name__ == "__main__":
    main()

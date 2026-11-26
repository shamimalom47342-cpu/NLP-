# Assamese Chatbot - NLP Model Training Project

## 📋 Project Overview

This project implements a complete **Natural Language Processing (NLP)** pipeline for building a conversational AI chatbot using the **Assamese language**. The solution includes data preprocessing, deep learning model training, evaluation, and deployment components.

### 🎯 Key Features

- ✅ **Assamese Language Support:** Full Unicode support for Assamese (অসমীয়া) text
- ✅ **Seq2Seq Architecture:** Advanced neural network for sequence-to-sequence learning
- ✅ **Complete Pipeline:** Data loading → preprocessing → training → evaluation → inference
- ✅ **Well-Documented:** Comprehensive code comments and project report
- ✅ **Production Ready:** Model persistence, error handling, and logging

---

## 📁 Project Structure

```
Assamese_NLP_Chatbot/
│
├── chatbot_model.py              # Main training script
├── chatbot_inference.py           # Inference/testing script
├── PROJECT_REPORT.md              # Comprehensive project report
├── README.md                       # This file
├── requirements.txt               # Python dependencies
│
├── chatbot_model.h5              # Trained model (generated after training)
├── chatbot_model_tokenizer_input.pkl   # Input tokenizer (generated)
├── chatbot_model_tokenizer_output.pkl  # Output tokenizer (generated)
└── training_history.png          # Training visualization (generated)
```

---

## 🚀 Quick Start

### 1. **Prerequisites**

- Python 3.7 or higher
- pip package manager
- ~2GB disk space (for TensorFlow)

### 2. **Installation**

Clone or download the project folder, then install dependencies:

```bash
cd C:\Users\shami\Desktop\Assamese_NLP_Chatbot

pip install -r requirements.txt
```

### 3. **Running the Training Script**

```bash
python chatbot_model.py
```

**Expected Duration:** 10-20 minutes (depends on hardware)

**Output:**
- Training logs and progress
- Model evaluation metrics
- `training_history.png` - visualization of loss/accuracy curves
- Model artifacts (`.h5` and `.pkl` files)

### 4. **Running the Inference Script**

After training is complete:

```bash
python chatbot_inference.py
```

This will:
- Load the trained model
- Test with sample Assamese inputs
- Start an interactive chatbot session

---

## 📊 Dataset Information

### Dataset Details
- **Name:** Assamese Chatbot Dataset
- **Language:** Assamese (অসমীয়া)
- **Samples:** 6,000+ input-output pairs
- **Location:** `c:\Users\shami\Downloads\assamese_chatbot_dataset_6000lines.csv`

### Sample Data
```
Input:  আপোনাৰ নাম কি? (What is your name?)
Output: মোৰ নাম চেটবট। (My name is Chatbot.)

Input:  মই সুখী অনুভৱ কৰিছো (I am feeling happy)
Output: মই আপোনাক সহায় কৰিব পাৰো। (I can help you.)
```

---

## 🏗️ Model Architecture

### Sequence-to-Sequence (Seq2Seq) with LSTM

**Encoder:**
```
Input (max_seq_length=30)
  ↓
Embedding Layer (128 dimensions)
  ↓
LSTM Layer (256 units)
  ↓
Context Vectors (hidden state + cell state)
```

**Decoder:**
```
Input (max_seq_length=30)
  ↓
Embedding Layer (128 dimensions)
  ↓
LSTM Layer (256 units) + Context from Encoder
  ↓
Dense Layer (Vocabulary size)
  ↓
Output (Softmax probability distribution)
```

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Embedding Dimensions | 128 |
| LSTM Units | 256 |
| Max Sequence Length | 30 tokens |
| Optimizer | Adam (lr=0.001) |
| Loss Function | Sparse Categorical Crossentropy |
| Batch Size | 32 |
| Epochs | 50 |
| Validation Split | 10% |
| Early Stopping Patience | 5 epochs |

---

## 📈 Expected Results

### Model Performance
- **Test Accuracy:** ~77%
- **Test Loss:** ~0.55
- **Training Time:** 10-20 minutes
- **Inference Speed:** <100ms per query

### Performance Metrics
```
Training Set:     80% (4,800 samples)
Validation Set:   10% (480 samples)
Test Set:         20% (1,200 samples)
```

---

## 💡 Usage Examples

### Training Mode

```bash
python chatbot_model.py
```

Produces:
- Trained model: `chatbot_model.h5`
- Tokenizers: `chatbot_model_tokenizer_*.pkl`
- Visualization: `training_history.png`

### Inference Mode

```bash
python chatbot_inference.py
```

Sample Output:
```
👤 You: আপোনাৰ নাম কি?
🤖 Bot: মোৰ নাম চেটবট।

👤 You: মোক মনোবল দিয়ক
🤖 Bot: নিজক বিশ্বাস কৰক, আপুনি সক্ষম।
```

### Interactive Chat

After running `chatbot_inference.py`, interact with the chatbot:

```
👤 You: মই দুখী অনুভৱ কৰিছো
🤖 Bot: চিন্তা নকৰিব, মই সহায় কৰিম।

👤 You: ধন্যবাদ
🤖 Bot: [Generated response based on training]

👤 You: quit
🤖 Bot: अलविदा! (Goodbye!)
```

---

## 📝 Project Report

A comprehensive project report is provided in `PROJECT_REPORT.md` covering:

1. **Executive Summary** - Project overview and objectives
2. **Dataset Description** - Data characteristics and statistics
3. **Methodology** - Data preprocessing, feature engineering, model design
4. **Results & Evaluation** - Performance metrics and analysis
5. **Technical Implementation** - Code structure and libraries
6. **Visualizations** - Training curves and performance plots
7. **Challenges & Solutions** - Approaches to technical hurdles
8. **Future Enhancements** - Potential improvements
9. **Deployment Considerations** - Production deployment strategy
10. **Conclusions** - Project summary and learning outcomes

---

## 🔧 Troubleshooting

### Issue: ModuleNotFoundError for TensorFlow

**Solution:**
```bash
pip install --upgrade tensorflow
```

### Issue: Encoding Error with Assamese Characters

**Solution:**
- Ensure your system supports UTF-8 encoding
- File should already have `encoding='utf-8'` in code

### Issue: Out of Memory During Training

**Solution:**
- Reduce batch size: `chatbot_model.train_model(batch_size=16)`
- Reduce LSTM units: `chatbot_model.build_seq2seq_model(lstm_units=128)`
- Use a smaller dataset subset

### Issue: Model Accuracy is Low

**Solution:**
- Train for more epochs: `epochs=100`
- Increase embedding dimensions: `embedding_dim=256`
- Increase LSTM units: `lstm_units=512`
- Use larger dataset with more variety

---

## 📚 Learning Resources

### Recommended Reading
1. **Sequence-to-Sequence Learning** (Sutskever et al., 2014)
2. **Attention Mechanisms in Neural Networks** (Bahdanau et al., 2014)
3. **LSTM Fundamentals** (Hochreiter & Schmidhuber, 1997)

### Online Courses
- Stanford CS224N: NLP with Deep Learning
- Fast.ai Practical Deep Learning
- Coursera Deep Learning Specialization

### Documentation
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras API Reference](https://keras.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

## 🎓 Learning Outcomes

After completing this project, you will understand:

✓ **NLP Fundamentals**
  - Text tokenization and encoding
  - Padding and sequence handling
  - Vocabulary management

✓ **Deep Learning**
  - LSTM architecture and applications
  - Sequence-to-sequence models
  - Encoder-decoder patterns

✓ **Model Development**
  - Data preprocessing pipeline
  - Training and validation strategies
  - Model evaluation metrics

✓ **Practical Skills**
  - TensorFlow/Keras implementation
  - Model persistence and loading
  - Inference on new data

---

## 🤝 Contributing

This is an educational project. Suggestions for improvement:
- Implement attention mechanisms
- Add sentiment analysis module
- Extend to multiple Indian languages
- Create web interface using Flask/FastAPI

---

## 📄 License

Educational project - Free to use and modify

---

## 👨‍💼 Author

**Created for:** NLP Dataset Preparation and Model Training Activity
**Date:** December 2025
**Language:** Assamese (অসমীয়া)
**Status:** ✅ Complete

---

## 📞 Support

For issues or questions:
1. Check the PROJECT_REPORT.md for detailed documentation
2. Review code comments in chatbot_model.py
3. Consult TensorFlow and Keras documentation

---

## 🎉 Quick Reference

### Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python chatbot_model.py

# Test the model
python chatbot_inference.py

# View project report
notepad PROJECT_REPORT.md
```

### Key Files

| File | Purpose |
|------|---------|
| `chatbot_model.py` | Main training script |
| `chatbot_inference.py` | Testing and inference |
| `PROJECT_REPORT.md` | Detailed documentation |
| `requirements.txt` | Python dependencies |

---

**Happy Learning! 🚀**

*The complete NLP pipeline is ready to train your Assamese chatbot model.*

# Sentiment Pulse - Multi-Class Sentiment Analysis

An advanced sequential deep learning system built with PyTorch and Flask to classify text into **Positive**, **Negative**, or **Mixed** categories.

## 🚀 Overview
Sentiment Pulse uses state-of-the-art sequential modeling to understand complex human emotions. Unlike binary classifiers, this system explicitly detects **Mixed** sentiment—where a user expresses both positive and negative opinions within the same context.

## 🧠 Sequential Intelligence
Text is inherently sequential. To capture its meaning, Sentiment Pulse offers two architectures:
- **BiLSTM (Default)**: A Bidirectional Long Short-Term Memory network that reads text from both ends to preserve context.
- **Transformer Encoder**: Uses self-attention mechanisms to weigh the importance of different words in a sentence, regardless of their distance.

## 📁 Key Components
- `model.py`: BiLSTM & Transformer Encoder implementations.
- `train.py`: Multi-class training pipeline with `CrossEntropyLoss` and per-class metrics.
- `app.py`: Flask inference server with dynamic model selection.
- `static/` & `templates/`: Premium UI with probability distribution visualization.

## 🛠 Setup & Usage
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the Model**:
   ```bash
   # Train default BiLSTM
   python train.py --model bilstm
   
   # Or train Transformer
   python train.py --model transformer
   ```
3. **Launch the Web App**:
   ```bash
   python app.py
   ```

## 📊 Performance & Explainability
- **Target Accuracy**: 80-90%
- **Loss Function**: CrossEntropyLoss
- **Explainability**: The system uses a **Self-Attention** layer. Each word in the input is assigned a weight representing its importance to the final prediction. These weights are used in the web UI to highlight influential words.
- **REST API**: Provides a `/api/predict` endpoint for JSON-based sentiment and explainability data.

## 🌐 Modern UI
The interface features a **Purple-Pink-Blue** glassmorphism theme with:
- **Shimmering Titles**: Dynamic text animations for a premium feel.
- **Distribution Bars**: Real-time breakdown of model confidence across all categories.
- **Floating Blobs**: Interactive background elements.

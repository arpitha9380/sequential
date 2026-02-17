from flask import Flask, render_template, request, jsonify
import torch
import torch.nn.functional as F
import os
from model import SentimentBiLSTM, SentimentTransformer
from preprocess import SentimentPreprocessor
from utils import load_config, get_device

app = Flask(__name__)

# Constants
DEVICE = get_device()
MODEL_PATH = 'model/model.pth'
VOCAB_PATH = 'model/vocabulary.pkl'

preprocessor = SentimentPreprocessor()
model = None
config = None

def load_resources():
    global model, preprocessor, config
    config = load_config()
    
    if os.path.exists(VOCAB_PATH) and config:
        preprocessor.load_vocab(VOCAB_PATH)
        vocab_size = len(preprocessor.vocab)
        num_classes = config.get('num_classes', 3)
        model_type = config.get('model_type', 'bilstm')
        
        if model_type == 'transformer':
            model = SentimentTransformer(vocab_size, num_classes=num_classes).to(DEVICE)
        else:
            model = SentimentBiLSTM(vocab_size, num_classes=num_classes).to(DEVICE)
            
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            model.eval()
            print(f"[{model_type.upper()}] Model and Vocab loaded successfully.")
        else:
            print("Model file not found. Please train the model first.")
    else:
        print("Required resources (Vocab/Config) not found.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not initialized. Please train the model.'}), 500
        
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
        
    text = data['text']
    clean_text = preprocessor.clean_text(text)
    tokens = clean_text.split()
    
    processed_text = preprocessor.tokenize_and_pad(text)
    input_tensor = torch.tensor(processed_text, dtype=torch.long).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        if config.get('model_type') == 'transformer':
            logits = model(input_tensor)
            probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()
            attn_weights = None
        else:
            logits, attn_weights = model(input_tensor)
            probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()
            attn_weights = attn_weights.squeeze().cpu().numpy()
        
    class_idx = int(probabilities.argmax())
    labels = {0: 'Negative', 1: 'Positive', 2: 'Mixed'}
    
    # Map tokens to weights
    word_importance = []
    if attn_weights is not None:
        for i in range(min(len(tokens), len(attn_weights))):
            word_importance.append({
                'token': tokens[i],
                'weight': float(attn_weights[i])
            })
    
    return jsonify({
        'sentiment': labels[class_idx],
        'confidence': float(probabilities[class_idx]),
        'distribution': {
            'Negative': float(probabilities[0]),
            'Positive': float(probabilities[1]),
            'Mixed': float(probabilities[2])
        },
        'explainability': word_importance
    })

if __name__ == '__main__':
    load_resources()
    app.run(debug=True, port=5000)

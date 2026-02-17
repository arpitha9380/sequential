import pandas as pd
import numpy as np
import re
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.model_selection import train_test_split

class SentimentPreprocessor:
    def __init__(self, max_length=200):
        self.max_length = max_length
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        self.word_counts = Counter()
        
    def clean_text(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text

    def build_vocab(self, texts, min_freq=2):
        for text in texts:
            cleaned = self.clean_text(text)
            self.word_counts.update(cleaned.split())
            
        idx = 2
        for word, count in self.word_counts.items():
            if count >= min_freq:
                self.vocab[word] = idx
                idx += 1
                
    def tokenize_and_pad(self, text):
        cleaned = self.clean_text(text)
        tokens = cleaned.split()
        indices = [self.vocab.get(token, self.vocab["<UNK>"]) for token in tokens]
        
        if len(indices) < self.max_length:
            indices += [self.vocab["<PAD>"]] * (self.max_length - len(indices))
        else:
            indices = indices[:self.max_length]
            
        return np.array(indices)

    def save_vocab(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.vocab, f)
            
    def load_vocab(self, path):
        with open(path, 'rb') as f:
            self.vocab = pickle.load(f)

class MultiClassDataset(Dataset):
    def __init__(self, texts, labels, preprocessor):
        self.texts = texts
        self.labels = labels
        self.preprocessor = preprocessor
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        processed_text = self.preprocessor.tokenize_and_pad(text)
        return torch.tensor(processed_text, dtype=torch.long), torch.tensor(label, dtype=torch.long)

def prepare_multi_data(csv_path, max_length=200):
    df = pd.read_csv(csv_path)
    
    # Expected columns: 'text' or 'review' and 'label' (0, 1, 2)
    texts = df['review'].values if 'review' in df.columns else df['text'].values
    labels = df['label'].values
    
    preprocessor = SentimentPreprocessor(max_length=max_length)
    preprocessor.build_vocab(texts)
    
    # Split: 80% train, 10% val, 10% test
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
    val_texts, test_texts, val_labels, test_labels = train_test_split(temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels)
    
    return preprocessor, (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)

import torch
import torch.nn as nn
import math

class SentimentBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, n_layers=2, dropout=0.5, num_classes=3):
        super(SentimentBiLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, 
                           hidden_dim, 
                           num_layers=n_layers, 
                           bidirectional=True, 
                           dropout=dropout if n_layers > 1 else 0,
                           batch_first=True)
        # Attention Layer
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, x):
        # x: [batch_size, seq_len]
        embedded = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)
        # lstm_out: [batch_size, seq_len, hidden_dim * 2]
        
        # Calculate attention weights
        attn_weights = self.attention(lstm_out) # [batch_size, seq_len, 1]
        attn_weights = torch.softmax(attn_weights, dim=1)
        
        # Context vector (weighted sum of lstm outputs)
        context = torch.sum(attn_weights * lstm_out, dim=1) # [batch_size, hidden_dim * 2]
        
        out = self.fc(self.dropout(context))
        return out, attn_weights # Return both logits and attention weights

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class SentimentTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, nhead=8, num_layers=3, dropout=0.5, num_classes=3):
        super(SentimentTransformer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(embedding_dim, nhead, dim_feedforward=512, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.fc = nn.Linear(embedding_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        # x: [batch_size, seq_len]
        embedded = self.embedding(x) * math.sqrt(self.embedding_dim)
        embedded = self.pos_encoder(embedded)
        output = self.transformer_encoder(embedded)
        # Global average pooling over the sequence dimension
        output = output.mean(dim=1) 
        output = self.dropout(output)
        return self.fc(output)

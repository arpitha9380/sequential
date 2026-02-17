import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from preprocess import prepare_multi_data, MultiClassDataset
from model import SentimentBiLSTM, SentimentTransformer
from utils import save_config, get_device
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def train_model(model_type='bilstm'):
    # Parameters
    MAX_LENGTH = 200
    BATCH_SIZE = 64
    EPOCHS = 15
    LR = 0.001
    DEVICE = get_device()
    
    # Check for multi-class data
    csv_path = 'Sentiment_Data_Multi.csv'
    if not os.path.exists(csv_path):
        print(f"Dataset {csv_path} not found. Creating a synthetic multi-class dataset.")
        data = {
            'review': [
                "I loved this movie", "It was terrible", "Amazing acting but weak plot",
                "I enjoyed it a lot", "Worst experience ever", "Good visuals however acting was bad",
                "Fantastic!", "Horrible boring movie", "Not bad although could be better"
            ] * 200,
            'label': [1, 0, 2] * 600 # 1: Pos, 0: Neg, 2: Mixed
        }
        df = pd.DataFrame(data)
        df.to_csv(csv_path, index=False)

    print("Preparing data...")
    preprocessor, train_data, val_data, test_data = prepare_multi_data(csv_path, MAX_LENGTH)
    preprocessor.save_vocab('model/vocabulary.pkl')
    
    train_dataset = MultiClassDataset(train_data[0], train_data[1], preprocessor)
    val_dataset = MultiClassDataset(val_data[0], val_data[1], preprocessor)
    test_dataset = MultiClassDataset(test_data[0], test_data[1], preprocessor)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    vocab_size = len(preprocessor.vocab)
    num_classes = 3
    
    if model_type == 'transformer':
        model = SentimentTransformer(vocab_size, num_classes=num_classes).to(DEVICE)
    else:
        model = SentimentBiLSTM(vocab_size, num_classes=num_classes).to(DEVICE)
    
    config = {
        'model_type': model_type,
        'vocab_size': vocab_size,
        'num_classes': num_classes,
        'max_length': MAX_LENGTH
    }
    save_config(config)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_loss = float('inf')
    
    print(f"Starting training with {model_type}...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_train_loss = 0
        all_preds, all_labels = [], []
        
        for texts, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            texts, labels = texts.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs, _ = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        avg_train_loss = epoch_train_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)
        train_losses.append(avg_train_loss)
        train_accs.append(train_acc)
        
        # Validation
        model.eval()
        epoch_val_loss = 0
        val_preds, val_labels_all = [], []
        with torch.no_grad():
            for texts, labels in val_loader:
                texts, labels = texts.to(DEVICE), labels.to(DEVICE)
                outputs, _ = model(texts)
                loss = criterion(outputs, labels)
                epoch_val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels_all.extend(labels.cpu().numpy())
                
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels_all, val_preds)
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs('model', exist_ok=True)
            torch.save(model.state_dict(), 'model/model.pth')
            print("Saved best model.")
            
    # Evaluation
    evaluate(model, test_loader, DEVICE)
    
    # Plotting
    plot_metrics(train_losses, val_losses, train_accs, val_accs)

def evaluate(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for texts, labels in test_loader:
            texts, labels = texts.to(device), labels.to(device)
            outputs, _ = model(texts)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, labels=[0, 1, 2])
    macro_f1 = precision_recall_fscore_support(all_labels, all_preds, average='macro')[2]
    cm = confusion_matrix(all_labels, all_preds)
    
    print("\n--- Final Metrics ---")
    print(f"Accuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f}")
    classes = ['Negative', 'Positive', 'Mixed']
    for i, name in enumerate(classes):
        print(f"{name}: Precision: {precision[i]:.4f}, Recall: {recall[i]:.4f}, F1: {f1[i]:.4f}")
    print("\nConfusion Matrix:\n", cm)

def plot_metrics(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()
    
    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(val_accs, label='Val Acc')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    
    plt.savefig('training_metrics.png')

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='bilstm', choices=['bilstm', 'transformer'])
    args = parser.parse_args()
    
    os.makedirs('model', exist_ok=True)
    train_model(model_type=args.model)

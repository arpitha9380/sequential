import json
import os
import torch

def save_config(config, path='model/config.json'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=4)

def load_config(path='model/config.json'):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

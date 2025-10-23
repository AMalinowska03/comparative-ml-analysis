import torch

def load_model(dataset_name):
    return torch.load(f"mlp/results/{dataset_name}-best-model.pth")

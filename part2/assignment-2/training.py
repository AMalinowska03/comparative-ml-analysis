import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(model, train_loader, criterion, optimizer):
    model.train()
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)

        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            pred = model(X_batch).argmax(dim=1)
            correct += pred.eq(y_batch.view_as(pred)).sum().item()
            total += y_batch.size(0)

    return correct / total


def process_training(model, train_loader, test_loader, model_name):
    os.makedirs("results/model", exist_ok=True)

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.05)

    train_accuracy = np.array([])
    test_accuracy = np.array([])

    best_model_acc = load_acc(model_name)
    for epoch in range(30):
        print(f"Epoch {epoch + 1}...")
        train(model, train_loader, criterion, optimizer)
        acc_train = evaluate(model, train_loader)
        acc = evaluate(model, test_loader)
        train_accuracy = np.append(train_accuracy, acc_train)
        test_accuracy = np.append(test_accuracy, acc)

        if acc > best_model_acc:
            best_model_acc = acc
            torch.save(model, f"results/model/{model_name}-best-model.pth")
            persist_acc(acc, model_name)

        print(f"Accuracy on epoch {epoch + 1} is {acc}, best accuracy is {best_model_acc}")
        print(f"Epoch {epoch + 1}... Done")
    return train_accuracy, test_accuracy


def persist_acc(acc, model_name):
    with open(f'results/model/{model_name}-best-acc.txt', 'w') as f:
        f.write(f'{acc}')

def load_acc(model_name):
    if not os.path.exists(f'results/model/{model_name}-best-acc.txt'):
        acc = 0
    else:
        with open(f'results/model/{model_name}-best-acc.txt', 'r') as f:
            acc = float(f.read())
    return acc
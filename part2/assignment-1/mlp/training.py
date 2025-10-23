import os

import optuna
import torch
import torch.nn as nn
import torch.optim as optim

from .model import SimpleMLP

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


def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            pred = model(X_batch).argmax(dim=1)
            correct += pred.eq(y_batch.view_as(pred)).sum().item()
            total += y_batch.size(0)

    return correct / total


def find_best_model(input_size, num_classes, train_loader, test_loader, dataset_name):
    os.makedirs("mlp/results", exist_ok=True)

    best_model_acc = 0.0

    def training(trial):
        nonlocal best_model_acc

        hidden_size = trial.suggest_int("hidden_size", 4, 128)
        lr = trial.suggest_float("lr", 1e-3, 1e-1, log=True)
        n_epochs = trial.suggest_int("n_epochs", 10, 150)

        print(f"Starting trial: hidden_size: {hidden_size}, lr: {lr},  n_epochs: {n_epochs}")

        model = SimpleMLP(input_size=input_size, hidden_size=hidden_size, num_classes=num_classes).to(DEVICE)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=lr)

        best_trial_acc = 0.0

        for epoch in range(n_epochs):
            print(f"Epoch {epoch + 1}/{n_epochs} processing...")

            train(model, train_loader, criterion, optimizer)

            acc = evaluate(model, test_loader)

            print(f"Accuracy: {acc:.2f}")

            trial.report(acc, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if acc > best_trial_acc:
                best_trial_acc = acc

            if acc > best_model_acc:
                best_model_acc = acc
                torch.save(model, f"mlp/results/{dataset_name}-best-model.pth")
                persist_params(hidden_size, lr, epoch + 1, acc, dataset_name)

            print(f"Epoch {epoch + 1}/{n_epochs} processing... Done")

        return best_trial_acc

    # Run study
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    study.optimize(training, n_trials=50)

    print("Best trial:")
    print(study.best_trial)


def persist_params(hidden_size, lr, n_epochs, acc, dataset_name):
    with open(f'mlp/results/{dataset_name}-best-params.txt', 'w') as f:
        f.write(f"hidden_size: {hidden_size}, lr: {lr}, n_epochs: {n_epochs}, acc: {acc}")
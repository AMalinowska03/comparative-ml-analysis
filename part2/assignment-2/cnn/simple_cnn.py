import numpy
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def forward(self, x):
        features = self.feature_extraction_block(x)
        out = self.classification_block(features)
        return out

    def feature_extraction_block(self, x):
        raise NotImplementedError("Must implement in subclass.")

    def classification_block(self, x):
        raise NotImplementedError("Must implement in subclass.")

    def predict_features_numpy(self, loader) -> tuple[numpy.ndarray, numpy.ndarray]:
        all_features = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(next(self.parameters()).device)
                features = self.feature_extraction_block(inputs)
                all_features.append(features.cpu().detach().numpy())
                all_labels.append(labels.numpy())
        return numpy.concatenate(all_features), numpy.concatenate(all_labels)

    def predict_numpy(self, x: numpy.ndarray) -> numpy.ndarray:
        with torch.no_grad():
            x = torch.tensor(x, dtype=torch.float32).to(next(self.parameters()).device)
            x = self.classification_block(x)
            _, predicted = torch.max(x, 1)
        return predicted.cpu().detach().numpy()


class CNN3Layer(SimpleCNN):
    def __init__(self, channels, num_features, num_classes):
        """
        CNN network with 2 convolutional layers using kernel size 3.
        :param channels: number of input channels (grays: 1, rgb: 3)
        :param num_features: number of last layer before MLP - number of extracted features
        :param num_classes: number of classes
        """
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 16, kernel_size=3, padding=1)
        self.max_pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.avg_pool = nn.AvgPool2d(2, 2)
        self.dropout2d = nn.Dropout2d(0.07)
        self.dropout = nn.Dropout(0.07)
        self.conv3 = nn.Conv2d(32, num_features, kernel_size=3, padding=1)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(num_features, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.avg_pool(x)
        x = self.dropout2d(x)
        x = self.conv3(x)
        x = self.adaptive_avg_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        out = self.fc2(x)
        return out


class CNN4Layer(SimpleCNN):
    def __init__(self, channels, num_features, num_classes):
        """
        CNN network with 3 convolutional layers using kernel size 5.
        :param channels: number of input channels (grays: 1, rgb: 3)
        :param num_features: number of last layer before MLP - number of extracted features
        :param num_classes: number of classes
        """
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=5, padding=2)
        self.max_pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.avg_pool = nn.AvgPool2d(2, 2)
        self.dropout2d = nn.Dropout2d(0.07)
        self.dropout = nn.Dropout(0.07)
        self.conv3 = nn.Conv2d(64, 16, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(16, num_features, kernel_size=5, padding=2)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(num_features, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.avg_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.avg_pool(x)
        x = self.dropout2d(x)
        x = self.conv4(x)
        x = self.adaptive_avg_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        out = self.fc2(x)
        return out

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
        all_predictions = []
        batch_size = 2048
        x_batches = numpy.array_split(x, len(x) // batch_size + (len(x) % batch_size > 0))

        with torch.no_grad():
            for batch in x_batches:
                batch_tensor = torch.tensor(batch, dtype=torch.float32).to(next(self.parameters()).device)
                batch_output = self.classification_block(batch_tensor)
                _, predicted = torch.max(batch_output, 1)
                all_predictions.append(predicted.cpu().detach().numpy())

        return numpy.concatenate(all_predictions)


class MnistCNN3Layer2Features(SimpleCNN):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 2, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.adaptive_max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class MnistCNN4Layer2Features(SimpleCNN):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(256, 2, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.adaptive_max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class ImagenetteCNN4Layer2Features(SimpleCNN):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(256, 2, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.adaptive_max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class ImagenetteCNN5Layer2Features(SimpleCNN):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=5, padding=2)
        self.conv5 = nn.Conv2d(256, 2, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv5(x)
        x = self.adaptive_max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class MnistCNN3Layer(SimpleCNN):
    def __init__(self, ):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(64 * (3 ** 2), 128) # 576 -> 128
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class MnistCNN4Layer(SimpleCNN):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(64, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class ImagenetteCNN4Layer(SimpleCNN):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(256, 16, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(16 * (14 ** 2), 128)  # 3584 - 128
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


class ImagenetteCNN5Layer(SimpleCNN):
    def __init__(self, ):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=5, padding=2)
        self.conv5 = nn.Conv2d(256, 32, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(32 * (7 ** 2), 128)  # 1568 -> 128
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv5(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x



class ImagenetteCNN5LayerOther(SimpleCNN):
    def __init__(self, ):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(256, 512, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(512, 128, kernel_size=5, padding=2)
        self.conv5 = nn.Conv2d(128, 32, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.max_pool2 = nn.MaxPool2d(3, 3)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(32 * (3 ** 2), 128)  # 1568 -> 128
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv5(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x



class ImagenetteCNN7Layer2Features1(SimpleCNN):
    def __init__(self, ):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=5, padding=2)
        self.conv5 = nn.Conv2d(256, 128, kernel_size=5, padding=2)
        self.conv6 = nn.Conv2d(128, 32, kernel_size=5, padding=2)
        self.conv7 = nn.Conv2d(32, 2, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv5(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv6(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv7(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

class ImagenetteCNN7Layer2Features2(SimpleCNN):
    def __init__(self, ):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(256, 128, kernel_size=5, padding=2)
        self.conv5 = nn.Conv2d(128, 64, kernel_size=5, padding=2)
        self.conv6 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        self.conv7 = nn.Conv2d(32, 2, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2, 128)
        self.linear2 = nn.Linear(128, 10)

    def feature_extraction_block(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv5(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv6(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv7(x)
        x = self.max_pool(x)
        return self.flatten(x)

    def classification_block(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x
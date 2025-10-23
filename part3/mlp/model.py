import os
import csv

import cv2
import numpy
import torch
import torch.nn as nn
import numpy as np
from torchvision.datasets import MNIST
from scipy.ndimage import label


TRANSFORMED_DATASETS_DIR = "datasets/mnist_extractions"

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        # print("out", out, out.shape)
        return out

    def predict(self, x: numpy.ndarray) -> numpy.ndarray:
        with torch.no_grad():
            x = torch.tensor(x, dtype=torch.float32).to(next(self.parameters()).device)
            x = self.forward(x)
            _, predicted = torch.max(x, 1)
        return predicted.cpu().detach().numpy()


class MNISTDataset:

    def __init__(self, filename):
        os.makedirs(TRANSFORMED_DATASETS_DIR, exist_ok=True)

        self.filename = filename
        self.train_path = f"{TRANSFORMED_DATASETS_DIR}/{self.filename}-train.csv"
        self.test_path = f"{TRANSFORMED_DATASETS_DIR}/{self.filename}-test.csv"

        self.X_train, self.y_train = self._load_or_extract(self.train_path, True)
        self.X_test, self.y_test = self._load_or_extract(self.test_path, False)

    def get_train_set(self):
        return self.X_train, self.y_train

    def get_test_set(self):
        return self.X_test, self.y_test

    def _load_or_extract(self, path, is_train):
        if os.path.exists(path):
            content = self._load(path)
            return content[:, :-1], content[:, -1].astype(int)
        else:
            mnist_data = MNIST(root="datasets", train=is_train, download=True)
            X, y = self._extract(mnist_data.data.numpy(), mnist_data.targets.numpy())
            path = self.train_path if is_train else self.test_path
            self._save(X, y, path)
            return X, y.astype(int)

    def _extract(self, images, labels):
        raise NotImplementedError("Must implement in subclass.")

    def _save(self, data, labels, path):
        dirs = os.path.dirname(path)
        if not os.path.exists(dirs):
            os.makedirs(dirs)
        with open(path, "w", newline="") as file:
            writer = csv.writer(file, delimiter=";")
            for row, label in zip(data, labels):
                writer.writerow(np.append(row, label))

    def _load(self, path):
        with open(path, "r") as file:
            reader = csv.reader(file, delimiter=";")
            data = [list(map(float, row[:-1])) + [int(float(row[-1]))] for row in reader]
        return np.array(data)


class MNISTFullDataset(MNISTDataset):

    def __init__(self):
        super().__init__("full")

    def _extract(self, images, labels):
        """
        Converts MNIST images to vectors.
        Each 28x28 image is flattened into a 784-element vector and normalized to the range [0,1].

        :param images: list of 28x28 MNIST images
        :param labels: image labels
        :return: tuple (image vectors, labels)
        """
        image_vectors = []
        for image in images:
            assert image.shape == (28, 28), "Obraz musi mieć rozmiar 28x28"

            image_vector = image.reshape(-1) / 255.0
            image_vectors.append(image_vector)

        return image_vectors, labels


class MNISTGradientsDataset(MNISTDataset):

    def __init__(self):
        super().__init__("gradients")

    def _extract(self, images, labels):
        """
        For list of images from MNIST dataset extracts characteristics as gradients on image sections
        - angle the color changes in.
            Image is divided into 16 squares, that are later used to calculate Sobel gradient on in order
            to find main gradient in each section, giving the direction of color changes on image and finding
            where number starts.
        :param labels: true label
        :param images: MNIST dataset
        :param filename: name of file to be saved
        :return: void; saves array with elements like [angle x 16] to given filename
        """
        gradients = []
        for image in images:
            assert image.shape == (28, 28), "Obraz musi mieć rozmiar 28x28"

            # Oblicz gradienty w poziomie i pionie
            sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

            # Oblicz kierunek gradientu (kąt) w każdym pikselu
            angles = np.arctan2(sobel_y, sobel_x)  # w radianach, zakres [-π, π]

            # Zamień na stopnie i znormalizuj do [0, 360)
            degrees = (np.degrees(angles) + 360) % 360

            # Przygotuj 16-komórkową siatkę (4x4), każda komórka ma 7x7 pikseli
            cell_size = 7
            feature_vector = []

            for i in range(4):
                for j in range(4):
                    cell = degrees[i * cell_size:(i + 1) * cell_size, j * cell_size:(j + 1) * cell_size]
                    cell_magnitude = np.hypot(sobel_x[i * cell_size:(i + 1) * cell_size, j * cell_size:(j + 1) * cell_size],
                                              sobel_y[i * cell_size:(i + 1) * cell_size, j * cell_size:(j + 1) * cell_size])

                    # Histogram kierunków w 8 przedziałach (np. co 45 stopni)
                    hist, _ = np.histogram(cell, bins=8, range=(0, 360), weights=cell_magnitude)
                    dominant_direction = np.argmax(hist)  # indeks dominującego kierunku (0-7)
                    feature_vector.append(dominant_direction)

            gradients.append(np.array(feature_vector, dtype=np.int64))  # np.array o 16 liczbach z zakresu 0–7
        return gradients, labels



class MNISTFillDataset(MNISTDataset):

    def __init__(self):
        super().__init__("fill")

    def _extract(self, images, labels):
        """
        For list of images from MNIST dataset extracts characteristics as percent of filled pixels in different areas of image.
            Image is divided into 16 squares, that are later analyzed based on pixel values, calculating amount
            of non-zero pixels in each section.
        :param images: MNIST dataset
        :param filename: name of file to be saved
        :return: void; saves array with elements like [fill x 16] to given filename
        """
        intensities = []
        for image in images:
            assert image.shape == (28, 28), "Obraz musi mieć rozmiar 28x28"

            # Przygotuj 16-komórkową siatkę (4x4), każda komórka ma 7x7 pikseli
            cells = (image > 0).astype(int).reshape(4, 7, 4, 7).swapaxes(1, 2)
            intensities.append(cells.mean(axis=(2, 3)).flatten())
        return intensities, labels



class MNISTLoopsAndVerticalFillDataset(MNISTDataset):

    def __init__(self):
        super().__init__("loops-and-vertical-fill")

    def _extract(self, images, labels):
        """
        For list of images from MNIST dataset extracts characteristics as number of loops appearing on image
        and ratio of vertical fill.
        :param images: MNIST dataset
        :param filename: name of file to be saved
        :return: void; saves array with elements like [loops, top_vs_bottom] to given filename
        """
        results = []
        for image in images:
            # Binarizacja (tło = 0, cyfry = 1)
            binary = (image > 0).astype(np.uint8)

            # Liczenie liczby pętli (komponentów połączonych wewnątrz cyfry)
            structure = np.ones((3, 3), dtype=int)
            labeled, num_labels = label(1 - binary, structure=structure)

            # Odetnij tło (label 0), licz tylko zamknięte wewnętrzne obszary
            # Ignorujemy największy komponent (tło), więc odejmujemy 1
            unique, counts = np.unique(labeled, return_counts=True)
            largest_label = unique[np.argmax(counts)]
            num_loops = np.sum((counts > 10) & (unique != 0) & (unique != largest_label))

            # Podział na górę i dół | stosunek ilości zamalowania na górze do dołu
            h = image.shape[0]
            top_half = image[:h // 2, :]
            bottom_half = image[h // 2:, :]
            # Wypełnienie górnej i dolnej połowy (czyli suma pikseli > 0)
            fill_top = np.sum(top_half > 0)
            fill_bottom = np.sum(bottom_half > 0)
            if fill_bottom == 0:
                fill_bottom += 0.00000001
            # Różnica w wypełnieniu
            top_vs_bottom = fill_top / fill_bottom
            results.append([num_loops, top_vs_bottom])
        return np.array(results), labels


import csv
import os

import cv2
import numpy as np
from torchvision.datasets import MNIST

TRANSFORMED_DATASETS_DIR = "datasets/transformed_mnist"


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


def get_examples():
    mnist_data = MNIST(root="datasets", train=False, download=True)
    X = mnist_data.data.numpy()
    # extraction_loop_fill_example_
    save_image_as_png(X[2], "extraction_loop_fill_example_1")
    save_image_as_png(X[134], "extraction_loop_fill_example_8")
    save_image_as_png(X[11], "extraction_loop_fill_example_6")
    save_image_as_png(X[422], "extraction_loop_fill_example_9")
    save_image_as_png(X[62], "extraction_loop_fill_example_9_gap")
    # extraction_gradient_example_
    save_image_as_png(X[30], "extraction_gradient_example_3")
    save_image_as_png(X[23], "extraction_gradient_example_5")
    # extraction_symetry_example_
    save_image_as_png(X[14], "extraction_symetry_example_1")
    save_image_as_png(X[2], "extraction_symetry_example_1_ascew")
    save_image_as_png(X[3], "extraction_symetry_example_0")
    save_image_as_png(X[30], "extraction_symetry_example_3")
    save_image_as_png(X[23], "extraction_symetry_example_5")
    # extraction_fill_example_
    save_image_as_png(X[14], "extraction_fill_example_1")
    save_image_as_png(X[34], "extraction_fill_example_7")


def save_image_as_png(image, filename):
    # Normalize image to the range [0, 255]
    image = np.uint8(image)  # Convert image to integer format
    output_dir = "examples_img"
    os.makedirs(output_dir, exist_ok=True)  # Create the folder if it doesn't exist

    filename = os.path.join(output_dir, f"{filename}.png")
    # Use OpenCV to save the image as PNG
    cv2.imwrite(filename, image)
import cv2
import numpy as np

from .mnist_dataset import MNISTDataset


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

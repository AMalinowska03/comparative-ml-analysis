import numpy as np

from .mnist_dataset import MNISTDataset


class MNISTSymetryDataset(MNISTDataset):

    def __init__(self):
        super().__init__("symetry")

    def _extract(self, images, labels):
        """
        For list of images from MNIST dataset extracts characteristics vertical and horizontal symetry
        of image cropped to written number area.
        :param images: MNIST dataset
        :param filename: name of file to be saved
        :return: void; saves array with elements like [vertical_symetry, horizontal_symetry] to given filename
        """
        symetries = []
        for image in images:
            assert image.shape == (28, 28), "Obraz musi mieć rozmiar 28x28"
            image = (image > 0).astype(np.uint8)
            # usunięcie marginesów liczby
            nonzero_rows = np.any(image, axis=1)
            nonzero_cols = np.any(image, axis=0)
            trimmed = image[np.ix_(nonzero_rows, nonzero_cols)]

            # Liczba aktywnych (niezerowych) pikseli
            active_pixels = np.count_nonzero(trimmed)
            if active_pixels == 0:
                # unikamy dzielenia przez zero, zapisujemy domyślną wartość
                symetries.append([1.0, 1.0])
                continue

            # # Symetria pionowa
            vertical_flip = np.fliplr(trimmed)
            vertical_diff = np.sum(np.abs(trimmed - vertical_flip))
            vertical_symmetry = vertical_diff / active_pixels

            # Symetria pozioma
            horizontal_flip = np.flipud(trimmed)
            horizontal_diff = np.sum(np.abs(trimmed - horizontal_flip))
            horizontal_symmetry = horizontal_diff / active_pixels

            symetries.append([vertical_symmetry, horizontal_symmetry])
        symetries = np.array(symetries)
        min_vals = symetries.min(axis=0)
        max_vals = symetries.max(axis=0)
        normalized_symetries = (symetries - min_vals) / (max_vals - min_vals)
        return normalized_symetries, labels

import numpy as np
from scipy.ndimage import label

from .mnist_dataset import MNISTDataset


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

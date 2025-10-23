from .mnist_dataset import MNISTDataset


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

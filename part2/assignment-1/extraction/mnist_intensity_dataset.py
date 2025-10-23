from .mnist_dataset import MNISTDataset


class MNISTIntensityDataset(MNISTDataset):

    def __init__(self):
        super().__init__("intensity")

    def _extract(self, images, labels):
        """
        For list of images from MNIST dataset extracts characteristics as average intensity in different areas of image.
            Image is divided into 16 squares, that are later analyzed based on pixel values, calculating mean value
            for each section.
        :param images: MNIST dataset
        :param filename: name of file to be saved
        :return: void; saves array with elements like [intensity x 16] to given filename
        """
        intensities = []
        for image in images:
            assert image.shape == (28, 28), "Obraz musi mieć rozmiar 28x28"

            # Przygotuj 16-komórkową siatkę (4x4), każda komórka ma 7x7 pikseli
            cells = image.reshape(4, 7, 4, 7).swapaxes(1, 2)
            intensities.append(cells.mean(axis=(2, 3)).flatten())
        return intensities, labels

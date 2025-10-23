from .mnist_dataset import MNISTDataset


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

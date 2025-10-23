import csv

import cv2
import numpy as np
import os
import torch

from PIL import Image
from torchvision.datasets import MNIST, Imagenette
from torchvision import transforms

from cnn.augmentations import translate_transformer, rotate_transformer, resize_crop_transformer, colors_transformer


def get_mnist_transform_example():
    mnist_data = MNIST(root="datasets", train=False, download=True)
    data = mnist_data.data.numpy()
    targets = mnist_data.targets.numpy()

    for i, (example, label) in enumerate(get_first_n_samples_for_different_labels(data, targets, 1)):
        print(f"............. label: {label}")
        save_image_as_png(example, f"mnist-base-{label}-example")
        example_pil_1 = Image.fromarray(example)
        example_pil_2 = Image.fromarray(example)

        translate = translate_transformer()
        translate_example = translate(example_pil_1)
        save_image_as_png(np.clip(np.array(translate_example)*255, 0 , 255), f"mnist-translate-{label}-example")

        rotate = rotate_transformer()
        rotate_example = rotate(example_pil_2)
        save_image_as_png(np.clip(np.array(rotate_example)*255, 0, 255), f"mnist-rotate-{label}-example")


def get_imagenette_transform_example():
    # Load the dataset
    if not os.path.exists("datasets/imagenette2"):
        dataset = Imagenette(root="datasets", split="val", download=True)
    else:
        dataset = Imagenette(root="datasets", split="val", download=False)

    resize_transform = transforms.Resize((224, 224))
    # Get first N images and labels as numpy arrays
    images = [np.array(resize_transform(img)) for img, _ in dataset]
    labels = [label for _, label in dataset]

    # Convert to NumPy arrays
    images_np = np.array(images)
    labels_np = np.array(labels)

    for i, (example, label) in enumerate(get_first_n_samples_for_different_labels(images_np, labels_np)):
        print(f"............. label: {label}")
        save_image_as_png(example, f"imagenette-base-{label}-example")
        example_pil_1 = Image.fromarray(example)
        example_pil_2 = Image.fromarray(example)

        resize_crop = resize_crop_transformer()
        resize_crop_example = resize_crop(example_pil_1)
        save_image_as_png(np.clip(np.array(resize_crop_example)*255,0,255).astype(np.uint8), f"imagenette-resize-crop-{label}-example")

        colors = colors_transformer()
        colors_example = colors(example_pil_2)
        save_image_as_png(np.clip(np.array(colors_example)*255,0,255).astype(np.uint8), f"imagenette-color-{label}-example")


def get_first_n_samples_for_different_labels(images, labels, n=3):
    seen_labels = set()
    samples = []

    for img, label in zip(images, labels):
        if label not in seen_labels:
            seen_labels.add(label)
            samples.append((img, label))

        if len(seen_labels) == n:
            break

    return samples


def save_image_as_png(image, filename):
    # Convert from torch.Tensor to NumPy if needed
    if isinstance(image, torch.Tensor):
        image = image.numpy()

    # Remove batch/channel dimension if present (e.g. (1, H, W) -> (H, W))
    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]

    # If still 3D but not in (H, W, C) format, convert it
    if image.ndim == 3 and image.shape[2] not in [1, 3, 4]:
        image = np.transpose(image, (1, 2, 0))
    # Normalize image to the range [0, 255]
    image = np.uint8(image)  # Convert image to integer format
    output_dir = "examples_img"
    os.makedirs(output_dir, exist_ok=True)  # Create the folder if it doesn't exist

    filename = os.path.join(output_dir, f"{filename}.png")
    # Use OpenCV to save the image as PNG
    cv2.imwrite(filename, image)


def save_acc_csv(accuracies, path):
    os.makedirs("results/augmentations_acc", exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(accuracies)

def save_training_results(training_results, dataset_name, model_name):
    os.makedirs("results/csv", exist_ok=True)
    with open(f"results/csv/{dataset_name}-{model_name}-training-results.csv", mode="w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(training_results.keys())
        writer.writerow(training_results.values())
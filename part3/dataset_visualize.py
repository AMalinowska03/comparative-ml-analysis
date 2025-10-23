import numpy as np
from matplotlib import pyplot as plt

from data_loader import load_dataset

def get_numpy_array_from_loader(dataloader):
    data_list = []
    targets_list = []
    for data, targets in dataloader:
        data_list.append(data.numpy())  # Konwertuj dane na numpy
        targets_list.append(targets.numpy())  # Konwertuj etykiety na numpy

    data_array = np.concatenate(data_list, axis=0)  # Połącz wszystkie dane
    targets_array = np.concatenate(targets_list, axis=0)  # Połącz wszystkie etykiety

    return data_array, targets_array

def display_all_classes(dataset_name, img_per_class=10):
    _, test_loader = load_dataset(dataset_name)
    dataset, labels = get_numpy_array_from_loader(test_loader)
    unique_labels = np.unique(labels)

    fig, axes = plt.subplots(len(unique_labels), img_per_class + 1, figsize=(img_per_class, 10))
    fig.suptitle('Images for all classes', fontsize=16)

    for row_idx, label in enumerate(unique_labels):
        class_images = dataset[labels == label][:img_per_class]  # Pobierz n obrazów dla każdej klasy
        image_indices = np.where(labels == label)[0][:img_per_class]  # Pobierz indeksy obrazów dla każdej klasy
        for col_idx, (img, img_idx) in enumerate(zip(class_images, image_indices)):
            if col_idx == 0:
                axes[row_idx, col_idx].text(0.5, 0.5, f'Class: {label}', ha='center', va='center', fontsize=12)
                axes[row_idx, col_idx].axis('off')  # Ukryj osie dla tekstu
            axes[row_idx, col_idx + 1].imshow(img.transpose(1, 2, 0))
            axes[row_idx, col_idx + 1].set_title(f'Idx: {img_idx}')
            axes[row_idx, col_idx + 1].axis('off')

    plt.tight_layout()
    plt.show()

from datetime import datetime

import numpy as np
import torch
from captum.metrics import infidelity, sensitivity_max

from cnn.simple_cnn import MnistCNN4Layer, ImagenetteCNN4Layer
from data_loader import load_dataset, load_model_by_name
from model.simple_mlp import SimpleMLP
from explainers.simple_explainer import LimeExplainer, IntegratedGradientsExplainer
from file_writer import save_plot, save_to_csv, prepare_mlp_attribution_info, prepare_attribution_content
from plotter import visualize_cnn_attribution, visualize_multiple_example_attribution
from dataset_visualize import display_all_classes
from wrong_prediction_finder import find_wrong_predictions, find_5_indices_per_class, get_labels

IRIS_EXAMPLES = [
    (0, [1, 5, 11, 12, 13]),
    (1, [0, 3, 4, 6, 8]),
    (2, [2, 7, 10, 16, 19])
]

WINE_EXAMPLES = [
    (0, [0, 1, 3, 5, 10]),
    (1, [4, 6, 8, 13, 15]),
    (2, [2, 7, 9, 11, 23])
]

CANCER_EXAMPLES = [
    (0, [1, 2, 5, 6, 7]),
    (1, [0, 3, 4, 8, 9])
]

MNIST_EXAMPLES = [
    (0, [3, 10, 13, 25, 28]),
    (1, [2, 5, 14, 29, 31]),
    (2, [1, 35, 38, 43, 47]),
    (3, [18, 30, 32, 44, 51]),
    (4, [4, 6, 19, 24, 27]),
    (5, [8, 15, 23, 45, 52]),
    (6, [11, 21, 22, 50, 54]),
    (7, [0, 17, 26, 34, 36]),
    (8, [61, 84, 110, 128, 134]),
    (9, [7, 9, 12, 16, 20])
]

MNIST_EXAMPLES_3 = [
    (0, [3, 10, 13]),
    (1, [2, 5, 14]),
    (2, [1, 35, 38]),
    (3, [18, 30, 32]),
    (4, [4, 6, 19]),
    (5, [8, 15, 23]),
    (6, [11, 21, 22]),
    (7, [0, 17, 26]),
    (8, [61, 84, 110]),
    (9, [7, 9, 12])
]

#     [
#     (0, [13, 192, 324]),
#     (1, [57, 107, 190]),
#     (2, [1, 149, 43, 244]),
#     (3, [3, 200, 195]),
#     (4, [4, 33, 159]),
#     (5, [23, 59, 211]),
#     (6, [21, 100, 341]),
#     (7, [0, 64, 83]),
#     (8, [61, 184, 242]),
#     (9, [12, 62, 185])
# ]

IMAGENETTE_EXAMPLES = [
    (0, [0, 1, 2]),
    (1, [387, 388, 389]),
    (2, [782, 783, 784]),
    (3, [1139, 1140, 1141]),
    (4, [1525, 1526, 1527]),
    (5, [1934, 1935, 1936]),
    (6, [2328, 2329, 2330]),
    (7, [2717, 2718, 2719]),
    (8, [3136, 3137, 3138]),
    (9, [3535, 3536, 3537])
]

IRIS_LABELS = ['setosa', 'versicolor', 'virginica']
WINE_LABELS = ['class_0', 'class_1', 'class_2']
CANCER_LABELS = ['malignant', 'benign']
MNIST_LABELS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
IMAGENETTE_LABELS = ['tench', 'English springer', 'cassette player', 'chain saw', 'church',
 'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute']


def evaluate_with_explainer(model_name, explainer_class, examples, label_dictionary, features_names, is_cnn=True, normalize=True):
    print(f'[{now_time()}] Evaluationg model {model_name} ..................')
    print(f'[{now_time()}] Loading model ..................')
    # 1. Load the model
    model = load_model_by_name(model_name)
    model = model.to("cpu")
    print(f'[{now_time()}] Loading model .................. DONE')

    # 2. Load the data
    print(f'[{now_time()}] Loading dataset ..................')
    _, test_loader = load_dataset(model_name, normalize=normalize)
    print(f'[{now_time()}] Loading dataset .................. DONE')

    # 3. Initialize explainer (e.g., LimeExplainer)
    print(f'[{now_time()}] Running explaining ..................')
    explainer = explainer_class(model)

    # 4. Run explanation on first batch only
    inputs, labels = next(iter(test_loader))
    inputs.requires_grad_()

    for (label, img_index_list) in examples:
        attribution_info = []
        measures = []
        for i, index in enumerate(img_index_list):
            print(f'[{now_time()}] Running prediction ..................')
            # Forward pass to get predicted class
            outputs = model(inputs[index].unsqueeze(0))
            pred = torch.argmax(outputs, dim=1)[0].item()
            print(f'[{now_time()}] Running prediction ..................DONE: ', pred)

            num_features = inputs[index].shape[0]
            def explanation_func(x):
                if type(x) is tuple:
                    x = x[0]
                if x.shape[0] != num_features:
                    x = x.view(-1, num_features)
                # print("x", x, x.shape, num_features)
                return explainer.explain(x, pred, segment=is_cnn)[0]

            def forward_for_explainer(x):
                print("forward x: ", x)
                logits = model.forward(x)  # shape: [batch_size, num_classes]
                preds = logits.argmax(dim=1)  # shape: [batch_size]
                # print(preds)
                # gather the logit corresponding to the predicted class for each sample
                # This returns a tensor of shape [batch_size], scalar output per sample
                # predicted_logits = logits.gather(1, preds.unsqueeze(1)).squeeze(1)
                # print("predicted_logits", predicted_logits)

                return preds

            # Run explainer
            if is_cnn:
                attributions, segments = explainer.explain(inputs[index], pred, segment=True)
                infid = infidelity(forward_for_explainer, perturb_func, inputs[index].unsqueeze(0), attributions, n_perturb_samples=10)
                sens = sensitivity_max(explanation_func, inputs[index], n_perturb_samples=1)
                visualize_cnn_attribution(inputs[index], labels[index], pred, attributions[0], label_dictionary, infid.item(), sens.mean().item(), segments)
                save_plot(f"{model_name}-{explainer_class.__name__}-explanation-for-{label_dictionary[label]}-nr-{i}.png")
            else:
                # Zapisywać attribution dla wielu przypadków pojedynczej klasy do jednego pliku i dodać średnią wartość
                attributions, _ = explainer.explain(inputs[index], pred)
                # print("attributions: ", attributions.shape)
                # print("inputs ", inputs.shape," ", inputs[index].shape)
                attribution_info.append((pred, prepare_mlp_attribution_info(attributions)))
                infid = infidelity(forward_for_explainer, perturb_func, inputs[index].unsqueeze(0), attributions, n_perturb_samples=10)
                sens = sensitivity_max(explanation_func, inputs[index], n_perturb_samples=1)
                measures.append([infid.item(), sens.mean().item()])

            # Output result (can be visualized or logged)
            print(f"Explainer: {explainer_class.__name__}, Actual class: {label_dictionary[labels[index]]}, Predicted class: {label_dictionary[pred]}")
            # print(f"Attributions: {attributions}")

        print(f'[{now_time()}] Running explaining .................. DONE')

        if len(attribution_info) > 0:
            formatted_attribution_info = prepare_attribution_content(attribution_info, label, label_dictionary)
            save_to_csv(f"{model_name}-{explainer_class.__name__}-explanation-for-{label_dictionary[label]}.csv", formatted_attribution_info)
            visualize_multiple_example_attribution(attribution_info, label, label_dictionary, features_names, measures)
            save_plot(f"{model_name}-{explainer_class.__name__}-explanation-for-{label_dictionary[label]}.png")

    print(f'[{now_time()}] Evaluationg model {model_name} .................. DONE')

def perturb_func(inputs):
    noise = 0.01 * torch.randn_like(inputs)
    return noise, inputs + noise



def main():
    models = [
        ["iris", False, True, IRIS_EXAMPLES, IRIS_LABELS, ['sepal width', 'sepal length', 'petal width', 'petal length']],
        ["wine", False, True, WINE_EXAMPLES, WINE_LABELS, ['Alcohol', 'Malicacid', 'Ash', 'Alcalinity of ash', 'Magnesium', 'Total phenols', 'Flavanoids', 'Nonflavanoid phenols', 'Proanthocyanins', 'Color intensity', 'Hue', '0D280/0D315', 'Proline'],],
        ["cancer", False, True, CANCER_EXAMPLES, CANCER_LABELS, ['Mean Radius', 'Mean Texture', 'Mean Parimeter', 'Mean Area', 'Mean Smoothness', 'Mean Compactness', 'Mean Concavity', 'Mean Concave Points', 'Mean Symmetry', 'Mean Fractal Dimension', 'Radius Error', 'Texture Error', 'Parimeter Error', 'Area Error', 'Smoothness Error', 'Compactness Error', 'Concavity Error', 'Concave Points Error', 'Symmetry Error', 'Fractal Dimension Error', 'Worst Radius', 'Worst Texture', 'Worst Parimeter', 'Worst Area', 'Worst Smoothness', 'Worst Compactness', 'Worst Concavity', 'Worst Concave Points', 'Worst Symmetry', 'Worst Fractal Dimension']],
        # ["mnist-full", False, True, MNIST_EXAMPLES, MNIST_LABELS],
        ["mnist-2-feature", False, True, MNIST_EXAMPLES, MNIST_LABELS, ['loops', 'fill vertical']],
        ["mnist-multiple-feature-fill", False, True, MNIST_EXAMPLES, MNIST_LABELS, ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16']],
        ["mnist-multiple-feature-gradient", False, True, MNIST_EXAMPLES, MNIST_LABELS, ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16']],
        ["mnist-cnn", True, True, MNIST_EXAMPLES_3, MNIST_LABELS, None],
        ["imagenette-cnn", True, False, IMAGENETTE_EXAMPLES, IMAGENETTE_LABELS, None],
    ]
    explainers = [LimeExplainer, IntegratedGradientsExplainer]

    for explainer in explainers:
        for config in models:
            evaluate_with_explainer(config[0], explainer, config[3], config[4], config[5], config[1], config[2])


def now_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    main()
    # find_wrong_predictions("cancer", limit=100)
    # display_all_classes("imagenette-cnn", img_per_class=30)
    # get_labels()



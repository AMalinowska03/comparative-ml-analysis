from typing import Any

import torch
from captum.attr import Lime, IntegratedGradients
from skimage.segmentation import slic
from torch import Tensor


class SimpleExplainer:
    def __init__(self, model):
        self.model = model

    def model_forward(self, x):
        return self.model(x)

    def explain(self, inputs: torch.Tensor, target: int, segment=False) -> tuple[Tensor, Any] | tuple[Tensor, None]:
        raise NotImplementedError


class LimeExplainer(SimpleExplainer):
    def __init__(self, model, n_samples=100, kernel_width=1.0):
        super().__init__(model)
        self.n_samples = n_samples
        self.kernel_width = kernel_width

        def similarity_fn(x, y, *args, **kwargs):
            original_input = x.view(1, -1)
            perturbed_inputs = y.view(y.shape[0], -1)
            cosine_sim = torch.nn.functional.cosine_similarity(
                perturbed_inputs, original_input.expand_as(perturbed_inputs), dim=1
            )
            return torch.exp(-((1 - cosine_sim) ** 2) / (self.kernel_width ** 2))

        self.lime = Lime(self.model_forward, similarity_func=similarity_fn)

    def model_forward(self, x):
        return self.model(x)

    def explain(self, inputs: torch.Tensor, target: int, segment=False) -> tuple[Tensor, Any] | tuple[Tensor, None]:
        print(inputs.shape)
        if segment:
            image_3ch = inputs.cpu().detach().numpy().transpose(1, 2, 0)  # [28, 28, 1]
            segments = slic(image_3ch, n_segments=100, compactness=0.1)
            return self.lime.attribute(inputs.unsqueeze(0), target=target, n_samples=self.n_samples,
                                       feature_mask=torch.tensor(segments)), segments
        else:
            return self.lime.attribute(inputs.unsqueeze(0), target=target, n_samples=self.n_samples), None


class IntegratedGradientsExplainer(SimpleExplainer):
    def __init__(self, model, steps=50):
        super().__init__(model)
        self.steps = steps
        self.integrated_gradients = IntegratedGradients(self.model_forward)

    def explain(self, inputs: torch.Tensor, target: int, segment=False) -> tuple[Tensor, Any] | tuple[Tensor, None]:
        return self.integrated_gradients.attribute(inputs.unsqueeze(0), target=target, n_steps=self.steps,
                                                   baselines=torch.zeros_like(inputs.unsqueeze(0))), None

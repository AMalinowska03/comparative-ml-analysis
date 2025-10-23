from torchvision import transforms


def get_transformer(name):
    if name == 'mnist-base':
        return mnist_base_transformer()
    elif name == 'imagenette-base':
        return imagenette_base_transformer()
    elif name == 'translate':
        return translate_transformer()
    elif name == 'rotate':
        return rotate_transformer()
    elif name == 'resize-crop':
        return resize_crop_transformer()
    elif name == 'colors':
        return colors_transformer()
    else:
        return None


def mnist_base_transformer():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])


def imagenette_base_transformer():
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize do wspólnego rozmiaru
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def translate_transformer():
    return transforms.Compose([
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=0),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])


def rotate_transformer():
    return transforms.Compose([
        transforms.RandomRotation(degrees=(-30, 30), fill=0),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])


def resize_crop_transformer():
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize do wspólnego rozmiaru
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),  # Zachowaj stały rozmiar, ale przybliż w dowolnym miejscu do zachowania minimum 75% zdj
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def colors_transformer():
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize do wspólnego rozmiaru
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

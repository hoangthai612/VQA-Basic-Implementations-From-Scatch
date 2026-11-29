"""Image preprocessing and augmentation pipelines for VQA."""

from typing import Dict

from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD


def get_data_transforms(img_size: int = 224) -> Dict[str, transforms.Compose]:
    
    """Return train and validation image transforms.

    Note:
        The MLP baseline flattens raw pixels into a fixed-length vector, so all
        three splits use ``data_transform['val']`` (no CenterCrop).
        
        The CNN + LSTM baseline uses ``data_transform['train']`` for training and
        ``data_transform['val']`` for validation/test.
    """
    return {
        "train" : transforms.Compose([
            transforms.Resize(size = (224, 224)),
            transforms.CenterCrop(size = 180),
            transforms.ColorJitter(brightness = 0.1, contrast = 0.1,
                                    saturation = 0.1),
            transforms.RandomHorizontalFlip(),
            transforms.GaussianBlur(3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize(size=(img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        ),
    }

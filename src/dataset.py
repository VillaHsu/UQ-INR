import os
import math
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, ToTensor, Normalize, Resize, ToPILImage
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from utils import compute_mean_std, compute_locations, prepare_targets

class CavityDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None, output_size=256):
        """
        Custom Dataset for cavity detection.
        
        Args:
            images_dir (str): Path to the directory containing images.
            labels_dir (str): Path to the directory containing label files.
            transform (callable, optional): Transformations to apply to images.
            output_size (int): The desired output size (for future use).
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_files = sorted(os.listdir(images_dir))
        self.label_files = sorted(os.listdir(labels_dir))
        self.transform = transform
        self.output_size = output_size

    def __len__(self):
        """
        Returns:
            int: Number of samples in the dataset.
        """
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        Retrieve an image and its corresponding target.

        Args:
            idx (int): Index of the sample.

        Returns:
            Tuple[torch.Tensor, List[BoxList]]: Image tensor and a list containing one BoxList object.

        """
        # Paths to the image and label file
        image_path = os.path.join(self.images_dir, self.image_files[idx])
        label_path = os.path.join(self.labels_dir, self.label_files[idx])

        # Load and transform the image
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        h, w = self.output_size, self.output_size
        coord = make_coord([h, w], flatten=False)
        
        cell = torch.tensor([2 / h, 2 / w], dtype=torch.float32)

        # Parse the label file to extract bounding boxes and labels
        class_feature = []  # List to store labels
        bboxes_feature = []  # List to store bounding boxes

        with open(label_path, 'r') as file:
            for line in file:
                values = list(map(float, line.strip().split()))
                if len(values) < 5:
                    raise ValueError(f"Invalid label format in file: {label_path}")
                label = int(values[0]) + 1  # Add 1 to labels (background is 0)
                coords = np.array(values[1:]).reshape(-1, 2)
                x_min, y_min = coords.min(axis=0)
                x_max, y_max = coords.max(axis=0)
                
                # Assuming coordinates are normalized in the range [0, 1]
                bboxes_feature.append([x_min, y_min, x_max, y_max])
                class_feature.append(label)

        targets = BoxList(torch.tensor(bboxes_feature), torch.tensor(class_feature))

        return image, targets, coord, cell


class BoxList:
    """
    A simple implementation of BoxList for handling bounding boxes and their labels.
    """
    def __init__(self, bboxes: torch.Tensor, labels: torch.Tensor, mode: str = "xyxy"):
        """
        Args:
            bboxes (Tensor): Bounding boxes in [x_min, y_min, x_max, y_max] format.
            labels (Tensor): Class labels corresponding to the bounding boxes.
            mode (str): Mode of the bounding boxes (default is "xyxy").
        """
        if bboxes.shape[0] != labels.shape[0]:
            raise ValueError("Mismatch between number of bounding boxes and labels.")
        
        self.bbox = bboxes
        self.labels = labels
        self.mode = mode

    def area(self) -> torch.Tensor:
        """
        Compute the area of each bounding box.

        Returns:
            Tensor: Area of each bounding box.
        """
        if self.mode == "xyxy":
            x_min, y_min, x_max, y_max = self.bbox.unbind(dim=1)
            return (x_max - x_min) * (y_max - y_min)
        raise NotImplementedError(f"Area computation is not supported for mode: {self.mode}")

    def get_field(self, field_name: str) -> torch.Tensor:
        """
        Retrieve a specific field from the BoxList.

        Args:
            field_name (str): Name of the field to retrieve.

        Returns:
            Tensor: The requested field.
        """
        if field_name == "labels":
            return self.labels
        raise KeyError(f"Field '{field_name}' not found in BoxList.")

def tensor_to_image(t) -> np.ndarray:
    """
    Return a PIL image (RGB)
    """
    img = Compose([ToPILImage(),])(t)
    return np.array(img)

import matplotlib.pyplot as plt

def get_all_box_areas(dataset):
    """
    Iterate over the entire dataset, collect the area of each bounding box.
    Returns a list of all bounding-box areas (floats).
    """
    all_areas = []
    for i in range(len(dataset)):
        # Retrieve the image and target
        _, target = dataset[i]
        # target is a BoxList; we can call target.area()
        box_areas = target.area()  # shape [num_boxes] per image
        all_areas.extend(box_areas.tolist())
    return all_areas

def make_coord(shape, ranges=None, flatten=True):
    """ Make coordinates at grid centers.
    """
    coord_seqs = []
    for i, n in enumerate(shape):
        if ranges is None:
            v0, v1 = -1, 1
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing="ij"), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret
'''
# Example usage:
dataset = CavityDataset(
    images_dir="../data/composite/train/images",
    labels_dir="../data/composite/train/labels",
    transform=Compose([Resize((1024, 1024)), ToTensor()]),
    output_size=256,
)

all_areas = get_all_box_areas(dataset)  # or val_dataset
print(f"Collected {len(all_areas)} bounding-box areas.")
all_areas_np = np.array(all_areas)
# Basic statistics
print("Min area: ", all_areas_np.min())
print("Max area: ", all_areas_np.max())
print("Mean area:", all_areas_np.mean())
print("Median area:", np.median(all_areas_np))

# Plot a histogram
plt.hist(all_areas_np, bins=50, alpha=0.7, edgecolor='black')
plt.title("Histogram of Bounding-Box Areas")
plt.xlabel("Area (in normalized coords if your data is 0..1)")
plt.ylabel("Frequency")
plt.show()
'''

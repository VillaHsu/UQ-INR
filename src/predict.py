import argparse
import os
import random
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T
from model import INRObjectDetection  # Import your trained model
from utils import apply_nms, compute_mean_std # Ensure these functions exist
from dataset import CavityDataset  # Your dataset class
from torch.utils.data import DataLoader

# Custom collate function for handling BoxList objects
def custom_collate(batch):
    """
    Custom collate function to handle BoxList objects in batches.
    Args:
        batch (list): List of tuples (image, targets).
    Returns:
        Tuple[Tensor, list]: Batched images and list of BoxList objects.
    """
    images = torch.stack([item[0] for item in batch])  # Stack images into a tensor
    targets = [item[1] for item in batch]  # Keep targets as a list
    return images, targets

def visualize_boxes(image, detections, ground_truth=None, class_names=None, save_path=None):
    """
    Visualize detection results.

    Args:
        image (Tensor): Image tensor in shape [C, H, W].
        detections (Tensor): Detections containing [x_min, y_min, x_max, y_max, score, class].
        ground_truth (Tensor, optional): GT boxes [x_min, y_min, x_max, y_max].
        class_names (list, optional): List of class names.
        save_path (str, optional): If provided, saves the image.
    """
    image = image.permute(1, 2, 0).cpu().numpy()
    image = (image - image.min()) / (image.max() - image.min())  # Normalize

    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(image)

    # Draw GT boxes (Green)
    if ground_truth is not None:
        for box in ground_truth:
            x_min, y_min, x_max, y_max = box.cpu().numpy()
            rect = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                 linewidth=1, edgecolor='g', facecolor='none')
            ax.add_patch(rect)
        ax.plot([], [], color="green", label="Ground Truth")

    # Draw detected boxes (Red)
    for det in detections:
        x_min, y_min, x_max, y_max, score, cls_id = det.cpu().numpy()
        # ✅ Fix: Ensure cls_id is within bounds
        cls_id = int(cls_id) if class_names and int(cls_id) < len(class_names) else 0
        #label = f"{class_names[cls_id]}: {score:.2f}" if class_names else f"Class {cls_id}: {score:.2f}"
        rect = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                             linewidth=1, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        #ax.text(x_min, y_min - 5, label, color="red", fontsize=10, bbox=dict(facecolor='white', alpha=0.5))
    ax.plot([], [], color="red", label="Detections")

    ax.legend()        
    plt.axis("off")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"Saved detection visualization: {save_path}")
    #plt.show()

def predict_and_visualize(model, image_path, label_path, transform, device, output_size, output_path, score_threshold, iou_threshold):
    """
    Runs inference on a single image and visualizes results.

    Args:
        model (torch.nn.Module): Trained INRObjectDetection model.
        image_path (str): Path to the image.
        label_path (str): Path to the label file.
        transform (torchvision.transforms): Image transformation pipeline.
        device (torch.device): The device (CPU/GPU).
        output_size (int): The model's expected output size.
        score_threshold (float): Minimum confidence score to display.
    """
    model.eval()

    # ✅ Load and transform image
    image = Image.open(image_path).convert("RGB")
    #orig_width, orig_height = image.size  # Get original dimensions
    image_tensor = transform(image).unsqueeze(0).to(device)
    orig_width, orig_height = image_tensor.size(dim=2), image_tensor.size(dim=3)

    stride = 1024 / output_size #orig_width / output_size  # Ensure stride matches output size

    # ✅ Load and convert GT boxes
    gt_boxes = load_label(label_path, orig_width, orig_height) if os.path.exists(label_path) else None

    with torch.no_grad():
        cls_pred, reg_pred, centerness_pred = model(image_tensor)

        # Decode boxes and apply NMS
        detections = apply_nms([image_tensor.shape[0], image_tensor.shape[1], 1024, 1024], cls_pred, reg_pred, centerness_pred, stride=stride, score_threshold=score_threshold, iou_threshold=iou_threshold)

    # ✅ Convert detections to [x_min, y_min, x_max, y_max, score, class]
    detections_np = []
    for detection in detections[0]:  # Assuming detections[0] is the list of Detection objects
        if detection.score > score_threshold:  # Apply threshold here
            x_min, y_min, x_max, y_max = detection.bbox  # Extract bbox
            detections_np.append([x_min, y_min, x_max, y_max, detection.score, detection.object_class])

    # Convert to tensor
    detections_np = torch.tensor(detections_np) if detections_np else torch.empty((0, 6))

    # ✅ Visualize with GT boxes
    visualize_boxes(image_tensor[0], detections_np, ground_truth=gt_boxes, class_names=["Cavity"], save_path=output_path)


def load_label(label_path, img_width, img_height):
    """
    Loads a label file and converts polygon coordinates to bounding boxes.

    Args:
        label_path (str): Path to the label file.
        img_width (int): Width of the original image.
        img_height (int): Height of the original image.

    Returns:
        Tensor: Bounding boxes in [x_min, y_min, x_max, y_max] format.
    """
    gt_boxes = []

    with open(label_path, "r") as f:
        for line in f:
            values = list(map(float, line.strip().split()))
            class_id = int(values[0])  # Extract class label (always 0 for cavities)
            coords = np.array(values[1:]).reshape(-1, 2)  # Convert to [N, 2] format
            
            # Convert normalized coordinates to absolute pixel values
            coords[:, 0] *= img_width  # Scale x-coordinates
            coords[:, 1] *= img_height  # Scale y-coordinates

            # Find bounding box: (x_min, y_min, x_max, y_max)
            x_min, y_min = coords.min(axis=0)
            x_max, y_max = coords.max(axis=0)

            gt_boxes.append([x_min, y_min, x_max, y_max])  # Store bbox

    return torch.tensor(gt_boxes) if gt_boxes else torch.empty((0, 4))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate INRObjectDetection Model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to dataset (both images and labels)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model checkpoint")
    parser.add_argument("--output_size", type=int, required=True, help="Output size of the image")
    parser.add_argument("--imgsz", type=int, default=512, help="Input image size")
    args = parser.parse_args()

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = INRObjectDetection(args.output_size, args.imgsz).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # ✅ Define dataset paths
    image_dir = os.path.join(args.data_path, "images")
    label_dir = os.path.join(args.data_path, "labels")

    train_image_dir = image_dir.replace("test", "train")  # ✅ Change "test" to "train"
    train_label_dir = label_dir.replace("test", "train")  # ✅ Change "test" to "train"

    mean, std = compute_mean_std(train_image_dir)

    transform = T.Compose([T.Resize(args.imgsz), 
                         T.ToTensor(),
                         T.Normalize(mean=[0, mean[1], mean[2]], std=[1, std[1], std[2]])])

    output_dir = "../output/motion_correction/"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # ✅ Select a random image
    image_files = sorted(os.listdir(image_dir))  # Ensure proper order
    # Iterate through all images
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        label_path = os.path.join(label_dir, image_file.replace(".png", ".txt"))
        output_path = os.path.join(output_dir, image_file)
        predict_and_visualize(model, image_path, label_path, transform, device, args.output_size, output_path, 0.05, 0.4)

    '''
    random_index = random.randint(0, len(image_files) - 1)
    image_path = os.path.join(image_dir, image_files[random_index])
    label_path = os.path.join(label_dir, image_files[random_index].replace(".png", ".txt"))  # Adjust if using .jpg
    
    # ✅ Run inference
    predict_and_visualize(model, image_path, label_path, transform, device, args.output_size)
    '''
#python predict.py --data_path ../data/small_cavity/test/ --model_path ../logs/best_model_1024_small.pth --imgsz 1024 --output_size 256
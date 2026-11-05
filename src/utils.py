import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import numpy as np
from PIL import Image
import os
from torchvision.transforms import ToTensor
import torchvision.ops as ops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Tuple, List
import math
from dataclasses import dataclass


INF = 100000000

@dataclass
class Detection:
    score: float
    object_class: int
    bbox: np.ndarray  # (min_x, min_y, max_x, max_y)

def compute_mean_std(images_dir):
    """
    Compute mean and standard deviation of images in the dataset.
    Args:
        images_dir (str): Path to the directory with image files.
    Returns:
        mean (float): Mean pixel value.
        std (float): Standard deviation of pixel values.
    """
    image_files = sorted(os.listdir(images_dir))
    pixel_values = []

    for image_file in image_files:
        image_path = os.path.join(images_dir, image_file)
        image = Image.open(image_path).convert("RGB")
        image_tensor = ToTensor()(image)  # Convert to tensor [C, H, W]
        pixel_values.append(image_tensor.view(3,-1))

    # Stack all images into a single tensor [N, C, H, W]
    pixel_values = torch.cat(pixel_values, dim=1)

    # Calculate mean and std per channel
    mean = pixel_values.mean(dim=1)
    std = pixel_values.std(dim=1)
    return mean.tolist(), std.tolist()

def compute_centerness_targets(reg_targets):
    left_right = reg_targets[:, [0, 2]]
    top_bottom = reg_targets[:, [1, 3]]
    centerness = (left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]) * \
                  (top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0])
    return torch.sqrt(centerness)

def apply_nms(img_shape, pred_cls, pred_boxes, pred_centerness, stride, score_threshold=0.05, iou_threshold=0.3):
    """
    Apply Non-Maximum Suppression (NMS) independently for each image in batch.

    Args:
        pred_cls (Tensor): Classification scores [B, H, W, 1].
        pred_boxes (Tensor): Predicted bounding boxes in [l, t, r, b] format [B, H, W, 4].
        pred_centerness (Tensor): Centerness scores [B, H, W, 1].
        stride (float): Scaling factor to map feature space to image space.
        score_threshold (float): Minimum confidence score for a detection.
        iou_threshold (float): IoU threshold for NMS.

    Returns:
        List[Tensor]: Filtered bounding boxes after NMS for each image in batch.
        List[Tensor]: Filtered scores after NMS for each image in batch.
    """

    SMALL_THRESHOLD_RATIO = 0.001  # Example: Small cavities < 0.1% of image size

    # Compute dynamic thresholds
    small_threshold = SMALL_THRESHOLD_RATIO * (img_shape[2] * img_shape[3])

    device = pred_cls.device  # Ensure all tensors stay on the same device
    batch_size, H, W, num_classes = pred_cls.shape

    # Decode bounding boxes (convert from offsets to absolute coordinates)
    decoded_boxes = decode_boxes(img_shape, pred_boxes, stride)
    
    #print("Decoded Boxes:", decoded_boxes[0,:5,:5])
    all_centerness = pred_centerness.reshape(batch_size, -1)
    all_boxes = decoded_boxes.reshape(batch_size, -1, 4)

    if num_classes == 1:
        # Single-class case: Use sigmoid activation if not already applied
        all_scores = pred_cls.squeeze(-1).reshape(batch_size, -1)  # [B, H*W]
        class_indices = (all_scores > 0.5).long()
        #class_indices = torch.ones_like(all_scores, dtype=torch.long, device=device)  # All class indices = 1
    else:
        # Multi-class case: Get max confidence per location
        all_scores, class_indices = torch.max(pred_cls.reshape(batch_size, -1, num_classes), dim=2)

    # Output lists for per-image results
    batch_boxes, batch_scores, batch_classes = [], [], []

    for i in range(batch_size):  # Process each image separately
        final_scores = all_scores[i] * all_centerness[i]
       
        valid_mask = final_scores > score_threshold

        # Filter boxes, scores, and classes
        final_boxes = all_boxes[i][valid_mask]
        final_scores = final_scores[valid_mask]
        final_classes = class_indices[i][valid_mask]              

        num_detections = min(final_scores.shape[0], 500) #max detection = 3000
        top_scores, top_indices = torch.topk(final_scores, num_detections, dim=0)
        #_, top_detection_indices = torch.topk(class_scores_i, num_detections, dim=0)

        # Select top detections
        top_boxes = final_boxes[top_indices]
        top_classes = final_classes[top_indices]

        # ✅ **Dynamic IoU Thresholding for Small Objects**
        box_areas = (top_boxes[:, 2] - top_boxes[:, 0]) * (top_boxes[:, 3] - top_boxes[:, 1])
        small_object_mask = box_areas < small_threshold  # Threshold for small objects
        iou_thresh_adjusted = torch.where(small_object_mask, 0.1, iou_threshold)

        boxes_to_keep = ops.nms(top_boxes, top_scores, iou_thresh_adjusted.mean())        

        top_boxes_i = top_boxes[boxes_to_keep]
        top_classes_i = top_classes[boxes_to_keep]
        top_scores_i = top_scores[boxes_to_keep]

        batch_boxes.append(top_boxes_i) # [B, H*W, 4]
        batch_classes.append(top_classes_i) # [B, H*W, 1]
        batch_scores.append(top_scores_i) # [B, H*W, 1]

    return detections_from_net(batch_boxes, batch_classes, batch_scores)

def decode_boxes(img_shape, pred_boxes, stride):
    heights = img_shape[2]
    widths = img_shape[3]
    half_stride = stride // 2
    _, rows, cols, _ = pred_boxes.shape

    y = torch.linspace(stride//2, heights - stride//2, rows).to(pred_boxes.device)
    x = torch.linspace(stride//2, widths - stride//2, cols).to(pred_boxes.device)    

    center_y, center_x = torch.meshgrid(y, x)
    center_y = center_y.squeeze(0)
    center_x = center_x.squeeze(0)
    
    x_min = center_x - pred_boxes[:, :, :, 0] * stride
    y_min = center_y - pred_boxes[:, :, :, 1] * stride
    x_max = center_x + pred_boxes[:, :, :, 2] * stride
    y_max = center_y + pred_boxes[:, :, :, 3] * stride
    
    # Stack coordinates to get final bounding boxes
    decoded_boxes = torch.stack([x_min, y_min, x_max, y_max], dim=-1)
    
    return decoded_boxes # [B, H, W, 4]

def generate_targets(
    img_shape: torch.LongTensor,
    targets,
    stride: int,
    boundary_width: int = 1, # thickness of boundary band
    small_threshold: int = 30, # bounding box dimension threshold to be considered "small"
) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.FloatTensor, torch.ByteTensor, torch.ByteTensor]:
    """
    Given the shape of the input image, the box and class labels, and the stride of the 
    feature map, construct the model targets for FCOS at a **single feature map scale**.

    Args:
        img_shape (torch.LongTensor): Shape of the input image (batch_size, C, H, W).
        class_labels_by_batch (List[torch.LongTensor]): Class labels per batch.
        box_labels_by_batch (List[torch.FloatTensor]): Box labels per batch in xyxy format.
        stride (int): The downsampling factor (feature map stride).

    Returns:
        Tuple:
        - class_targets: (B, H, W), classification targets at each location.
        - box_targets: (B, H, W, 4), regression targets [l, t, r, b] for each location.
        - centerness_targets: (B, H, W), centerness scores for each location.
    """

    batch_size, _ ,img_h, img_w = img_shape
    feat_h = int(img_h // stride) # 80
    feat_w = int(img_w // stride) # 80
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize target tensors
    class_targets = torch.zeros(batch_size, feat_h, feat_w, dtype=int, device=device)
    centerness_targets = torch.zeros(batch_size, feat_h, feat_w, device=device)
    box_targets = torch.zeros(batch_size, feat_h, feat_w, 4, device=device)

    # New: boundary_mask
    boundary_mask = torch.zeros(batch_size, feat_h, feat_w, dtype=torch.uint8, device=device)
    small_box_mask = torch.zeros(batch_size, feat_h, feat_w, dtype=torch.uint8, device=device)

    for batch in range(batch_size):
        gt_boxes = targets[batch].bbox.to(device)
        gt_labels = targets[batch].get_field("labels").long()

        if len(gt_boxes) == 0:
            continue

        gt_boxes_abs = gt_boxes * torch.tensor([img_w, img_h, img_w, img_h], device=device)
        
        heights = gt_boxes_abs[:, 3] - gt_boxes_abs[:, 1]
        widths = gt_boxes_abs[:, 2] - gt_boxes_abs[:, 0]
        areas = torch.mul(widths, heights)
        
        for j in torch.argsort(areas, dim=0, descending=True):
            if max(heights[j], widths[j]) < 0 or max(heights[j], widths[j]) > 1000000:
                continue

            min_x = max(int(gt_boxes_abs[j][0] / stride), 0)
            min_y = max(int(gt_boxes_abs[j][1] / stride), 0)
            max_x = min(int(gt_boxes_abs[j][2] / stride) + 1, feat_w)
            max_y = min(int(gt_boxes_abs[j][3] / stride) + 1, feat_h)

            obj_width, obj_height = max_x - min_x, max_y - min_y
            is_small_box = max(obj_width, obj_height) <= small_threshold #min_size_threshold

            for x in range(min_x, max_x):
                for y in range(min_y, max_y):
                    if x == 0 or y == 0 or x == max_x - 1 or y == max_y - 1:
                        dist = 0
                    else:                        
                        l, t, r, b = x - min_x, y - min_y, max_x - 1 - x, max_y - 1 - y
                        dist = math.sqrt((min(l, r) / float(max(l, r))+1e-6) * (min(t, b) / float(max(t, b))+1e-6))
                    
                    centerness = dist
                    #**Boost centerness for small objects**
                    centerness_targets[batch, y, x] = torch.clamp(
                    torch.tensor(centerness * (1.5 if is_small_box else 1.0), device=device), min=0.0, max=1.0)                                   
            
            class_targets[batch, min_y+1 : max_y-1, min_x+1 : max_x-1] = gt_labels[j]

            for x in range(min_x+1, max_x-1):
                for y in range(min_y+1, max_y-1):
                    target = torch.Tensor(
                        [
                            x - float(gt_boxes_abs[j][0]) / stride,
                            y - float(gt_boxes_abs[j][1]) / stride,
                            float(gt_boxes_abs[j][2]) / stride - x,
                            float(gt_boxes_abs[j][3]) / stride - y,
                        ])
                    box_targets[batch, y, x] = target

            # ----------------------------
            # small_box_mask
            # ----------------------------
            if is_small_box:
                # Mark the entire bounding box region (min_x:max_x, min_y:max_y)
                # as belonging to a small box
                small_box_mask[batch, min_y:max_y, min_x:max_x] = 1


            # BOUNDARY MASK
            # -------------------------
            # Mark a 'boundary_width' band around the edges of the box region
            # We clamp to ensure we don't go outside the [min_x, max_x, min_y, max_y] range
            # for each bounding box region
            for x in range(min_x, max_x):
                for y in range(min_y, max_y):
                    # Check if within boundary_width of box perimeter
                    near_left   = (x - min_x) < boundary_width
                    near_right  = (max_x - 1 - x) < boundary_width
                    near_top    = (y - min_y) < boundary_width
                    near_bottom = (max_y - 1 - y) < boundary_width

                    if near_left or near_right or near_top or near_bottom:
                        boundary_mask[batch, y, x] = 1

    return class_targets, box_targets, centerness_targets, boundary_mask, small_box_mask

def detections_from_net(boxes_by_batch, classes_by_batch, scores_by_batch=None) -> List[List[Detection]]:
    """
    - BHW[c] class index of each box (int)
    - BHW[p] class probability of each box (float)
    - BHW[xmin,ymin,xmax,ymax] (box dimensions, floats)
    """
    result = []

    for batch in range(len(classes_by_batch)):
        scores = scores_by_batch[batch] if scores_by_batch is not None else None
        classes = classes_by_batch[batch]
        boxes = boxes_by_batch[batch]

        result.append(
            [
                Detection(
                    score=scores[i].item() if scores is not None else 1.0,
                    object_class=classes[i].item(),
                    bbox=boxes[i].cpu().numpy().astype(int),
                )
                for i in range(boxes.shape[0]) #if classes[i] != 0
            ]
        )

    return result

def compute_f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0  # Avoid division by zero
    return 2 * (precision * recall) / (precision + recall)

def compute_locations(h, w, device, stride=8.0):
    shifts_x = torch.arange(0, w * stride, step=stride, dtype=torch.float32, device=device)
    shifts_y = torch.arange(0, h * stride, step=stride, dtype=torch.float32, device=device)
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    locations = torch.stack((shift_x.reshape(-1), shift_y.reshape(-1)), dim=-1) + stride / 2
    return locations

def prepare_targets(points, targets, img_size, stride):
    object_sizes_of_interest = points.new_tensor([0, INF]).expand(len(points), -1)  # [N, 2]
    labels, reg_targets = compute_targets_for_locations(points, targets, object_sizes_of_interest, img_size)

    # No need to split by level since there's only one scale
    labels_level_first = torch.cat(labels, dim=0)  # [N]

    reg_targets_level_first = torch.cat(reg_targets, dim=0)  # [N, 4]

    #stride = stride  # Define a fixed stride for single-scale detection
    reg_targets_level_first = reg_targets_level_first / stride

    return labels_level_first, reg_targets_level_first

def compute_targets_for_locations(locations, targets, object_sizes_of_interest, img_size):
    """
    Compute classification and regression targets for single-scale locations.

    Args:
        locations (Tensor): Shape [num_points, 2], feature map points (x, y).
        targets (List[BoxList]): Ground truth annotations for each image.

    Returns:
        labels (Tensor): Classification labels for each point.
        reg_targets (Tensor): Regression targets [l, t, r, b] for each point.
    """

    #h, w = feature_map_size, feature_map_size
    #normalized_locations = locations / torch.tensor([w, h], device=locations.device)

    labels = []
    reg_targets = []
    xs, ys = locations[:, 0], locations[:, 1]
    H, W = img_size, img_size

    for im_i in range(len(targets)):
        targets_per_im = targets[im_i]
        assert targets_per_im.mode == "xyxy"
        bboxes = targets_per_im.bbox.to(locations.device) * torch.tensor([W, H, W, H], device=locations.device)
        #bboxes = targets_per_im.bbox  # [M, 4]
        labels_per_im = targets_per_im.get_field("labels").to(locations.device)  # [M]
        #area = targets_per_im.area()  # [M]
        area = targets_per_im.area().to(locations.device) * (W * H)  # Scale the area to absolute pixel values

        # Compute distances from locations to the sides of the boxes
        l = xs[:, None] - bboxes[:, 0][None]
        t = ys[:, None] - bboxes[:, 1][None]
        r = bboxes[:, 2][None] - xs[:, None]
        b = bboxes[:, 3][None] - ys[:, None]
        reg_targets_per_im = torch.stack([l, t, r, b], dim=2)  # [N, M, 4]

        is_in_boxes = reg_targets_per_im.min(dim=2)[0] > 0  # [N, M]

        max_reg_targets_per_im = reg_targets_per_im.max(dim=2)[0]  # [N, M]

        # Limit the regression range for each location
        is_cared_in_the_level = (
            (max_reg_targets_per_im >= object_sizes_of_interest[:, [0]]) &
            (max_reg_targets_per_im <= object_sizes_of_interest[:, [1]])
        )  # [N, M]

        # Compute area for each location-box pair
        locations_to_gt_area = area[None].repeat(len(locations), 1)  # [N, M]
        locations_to_gt_area[is_in_boxes == 0] = INF
        locations_to_gt_area[is_cared_in_the_level == 0] = INF

        # Select the ground-truth box with minimal area for each location
        locations_to_min_area, locations_to_gt_inds = locations_to_gt_area.min(dim=1)

        # Assign regression targets and labels
        reg_targets_per_im = reg_targets_per_im[range(len(locations)), locations_to_gt_inds]  # [N, 4]
        labels_per_im = labels_per_im[locations_to_gt_inds]  # [N]
        labels_per_im[locations_to_min_area == INF] = 0  # Background label

        labels.append(labels_per_im)
        reg_targets.append(reg_targets_per_im)

    return labels, reg_targets
def first_compute_metrics(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """
    Compute precision, recall, and F1-score based on IoU threshold.

    Args:
        pred_boxes (Tensor): Predicted bounding boxes [M, 4].
        pred_scores (Tensor): Predicted confidence scores [M].
        gt_boxes (Tensor): Ground truth bounding boxes [G, 4].
        iou_threshold (float): IoU threshold for determining True Positives.

    Returns:
        dict: Dictionary containing precision, recall, and F1-score.
    """
    num_gt = len(gt_boxes)
    num_pred = len(pred_boxes)

    if num_gt == 0:
        return {"precision": 1.0 if num_pred == 0 else 0.0, "recall": 0.0, "f1": 0.0}

    if num_pred == 0 or pred_scores.numel() == 0:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}

    # Ensure both tensors are on the same device
    pred_boxes = pred_boxes.to(gt_boxes.device)

    # Compute IoU between each predicted box and ground truth
    iou_matrix = ops.box_iou(pred_boxes, gt_boxes)

    # Determine matches
    matched_gt = torch.zeros(num_gt, dtype=torch.bool, device=gt_boxes.device)  # Ground-truth tracking
    matched_pred = torch.zeros(num_pred, dtype=torch.bool, device=gt_boxes.device)  # Prediction tracking
    
    max_ious, max_idxs = iou_matrix.max(dim=1)  # Vectorized
    max_idxs = max_idxs.clamp(0, num_gt - 1)  # Prevent out-of-bounds indexing
    valid_matches = (max_ious >= iou_threshold) & (~matched_gt[max_idxs])  # Mask for valid matches

    matched_pred[valid_matches] = True
    matched_gt[max_idxs[valid_matches]] = True    

    tp = matched_pred.sum().item()
    fp = (num_pred - tp)
    fn = (num_gt - tp)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}
def visualize_boxes(image, pred_boxes, gt_boxes):
    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(image.permute(1, 2, 0).cpu())  # Convert to displayable format
    
    # Draw predicted boxes in red
    for box in pred_boxes:
        x_min, y_min, x_max, y_max = box.cpu().numpy()
        rect = patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
    
    # Draw ground-truth boxes in green
    for box in gt_boxes:
        x_min, y_min, x_max, y_max = box.cpu().numpy()
        rect = patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, linewidth=2, edgecolor='y', facecolor='none')
        ax.add_patch(rect)

    plt.show()
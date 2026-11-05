import torch
import torch.nn as nn
import torch.nn.functional as F

def focal_loss(box_cls_flatten, labels_flatten, alpha=0.25, gamma=3.0):
    """
    Compute focal loss for binary classification using BCEWithLogitsLoss, 
    normalized by the number of positive samples.
    
    Args:
        box_cls_flatten (Tensor): Predicted class scores (logits) of shape [N]
        labels_flatten (Tensor): Ground truth binary labels of shape [N] (0 or 1)
        alpha (float): Balancing factor for positive/negative samples
        gamma (float): Focusing parameter to down-weight easy examples
    
    Returns:
        Tensor: Scalar loss value, normalized by the number of positive samples.
    """
    # Apply sigmoid to get probabilities
    prob = box_cls_flatten  # [N]
    
    # Compute pt (probability of the correct class)
    pt = prob * labels_flatten + (1 - prob) * (1 - labels_flatten)  # [N]
    
    # Compute the focal weight
    focal_weight = (1 - pt).pow(gamma)  # [N]
    
    # Apply alpha balancing
    alpha_weight = alpha * labels_flatten + (1 - alpha) * (1 - labels_flatten)  # [N]
    
    # Compute binary cross-entropy loss (with reduction set to 'none')
    BCE_loss = F.binary_cross_entropy(box_cls_flatten, labels_flatten, reduction='none')  # [N]
    
    # Combine focal weight with BCE loss
    F_loss = alpha_weight * focal_weight * BCE_loss  # [N]

    return F_loss.sum()

def iou_loss(pred, target, weight=None):
    pred_left = pred[:, 0]
    pred_top = pred[:, 1]
    pred_right = pred[:, 2]
    pred_bottom = pred[:, 3]

    target_left = target[:, 0]
    target_top = target[:, 1]
    target_right = target[:, 2]
    target_bottom = target[:, 3]

    target_area = (target_left + target_right) * \
                  (target_top + target_bottom)
    pred_area = (pred_left + pred_right) * \
                (pred_top + pred_bottom)

    w_intersect = torch.min(pred_left, target_left) + torch.min(pred_right, target_right)
    g_w_intersect = torch.max(pred_left, target_left) + torch.max(pred_right, target_right)
    h_intersect = torch.min(pred_bottom, target_bottom) + torch.min(pred_top, target_top)
    g_h_intersect = torch.max(pred_bottom, target_bottom) + torch.max(pred_top, target_top)
    ac_uion = g_w_intersect * g_h_intersect + 1e-7
    area_intersect = w_intersect * h_intersect
    area_union = target_area + pred_area - area_intersect
    ious = (area_intersect + 1.0) / (area_union + 1.0)
    gious = ious - (ac_uion - area_union) / ac_uion

    losses = 1 - gious

    if weight is not None and weight.sum() > 0:
        return (losses * weight).sum()
    else:
        assert losses.numel() != 0
        return losses.sum() 

def compute_centerness_loss(pred, target):
    loss = F.binary_cross_entropy(pred, target, reduction="sum")

    return loss
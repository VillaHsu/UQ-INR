import os 
import numpy as np
import random
import argparse
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize, Resize
from model import INRObjectDetection
from dataset import CavityDataset, tensor_to_image
from loss import focal_loss, iou_loss, compute_centerness_loss
from utils import compute_mean_std, generate_targets, compute_centerness_targets, apply_nms, visualize_boxes, compute_f1_score
from tqdm import tqdm
from log import setup_logger
from metrics import compute_metrics
from typing import Tuple, List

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

def sample_inds(inds: torch.Tensor, quota: int) -> Tuple[torch.Tensor, int]:
    """
    Randomly sample up to `quota` indices from `inds`.
    Returns (chosen_inds, leftover_quota).
    """
    count = inds.numel()
    if count == 0:
        # No anchors in this category
        return inds.new_empty((0,), dtype=torch.long), quota  # All quota left
    pick_count = min(count, quota)
    chosen = inds[torch.randint(high=count, size=(pick_count,))]
    leftover = quota - pick_count
    return chosen, leftover

log_dir = "../logs"

def train_model(train_dir, val_dir, save_model_path, save_log, num_epochs=200, batch_size=1, learning_rate=1e-4, imgsz=1024, output_size=256):
    
    logger = setup_logger(log_dir, log_filename=save_log)
    '''
    seed = 1234
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    '''
    # Dataset and DataLoader
    training_path = train_dir
    training_path_image = os.path.join(training_path, "images")
    training_path_label = os.path.join(training_path, "labels")
    #training_path_seg = os.path.join(training_path, "seg")
    
    val_path = val_dir
    val_path_image = os.path.join(val_path, "images")
    val_path_label = os.path.join(val_path, "labels")
    #val_path_seg = os.path.join(val_path, "seg")

    mean, std = compute_mean_std(training_path_image)

    transform = Compose([Resize(imgsz), 
                         ToTensor(),
                         Normalize(mean=[0, mean[1], mean[2]], std=[1, std[1], std[2]])])

    transform_val = Compose([Resize(imgsz), 
                         ToTensor(),
                         Normalize(mean=[0, mean[1], mean[2]], std=[1, std[1], std[2]])])

    train_dataset = CavityDataset(training_path_image, training_path_label, 
                                    transform=transform, output_size=output_size)
    val_dataset = CavityDataset(val_path_image, val_path_label,
                                    transform=transform_val, output_size=output_size)

    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True, num_workers=4, collate_fn=custom_collate)
    val_dataloader = DataLoader(val_dataset, batch_size = batch_size, shuffle = False, num_workers=4, collate_fn=custom_collate)

    num_train_samples = len(train_dataloader.dataset)
    num_val_samples = len(val_dataloader.dataset)

    if torch.cuda.is_available():
        logger.info("Using Cuda")
        device = torch.device("cuda")
    else:
        logger.warning("Cuda not available, use cpu instead")
        device = torch.device("cpu")

    # Model, Loss, Optimizer
    model = INRObjectDetection(output_size, imgsz)
    model.to(device)

    pytorch_total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total Params: {pytorch_total_params}")
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total Trainable Params: {pytorch_total_params}")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    early_stopping_patience = 50
    no_improvement_epochs = 0

    best_f1 = 0

    for epoch in range(num_epochs):
        logger.info(f"Starting epoch {epoch+1}")
        model.train()

        train_loss = 0
        total_cls_loss = 0.0
        total_reg_loss = 0.0
        total_centerness_loss = 0.0

        for batch_idx, (images, targets) in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")):           
            images = images.to(device)
            cls_pred, reg_pred, centerness_pred = model(images)
            
            #location = compute_locations(output_size, output_size, device, imgsz/output_size)
            #labels, reg_targets = prepare_targets(location, targets, imgsz, imgsz/output_size) 
            labels, reg_targets, centerness_targets, boundary_mask, small_box_mask = generate_targets(
                images.shape, targets, stride=imgsz/output_size, boundary_width=1, small_threshold=10)

            box_cls_flatten = cls_pred.reshape(-1) # [B*H*W] 1
            box_regression_flatten = reg_pred.reshape(-1, 4) # [B*H*W, 4] 2
            centerness_flatten = centerness_pred.reshape(-1) # [B*H*W] 3

            labels_flatten = labels.reshape(-1) #[B*H*W] 1a
            reg_targets_flatten = reg_targets.reshape(-1, 4) # [B*H*W, 4] 2a
            centerness_targets_flatten = centerness_targets.reshape(-1) # 3a

#--------------------- 
#Guided Sampling Start...
#---------------------
            '''
            boundary_mask_flatten = boundary_mask.reshape(-1)   # [N], 1=boundary, 0=non-boundary
            small_box_mask_flatten = small_box_mask.reshape(-1)
            # Find positives
            pos_inds = torch.nonzero(labels_flatten > 0).squeeze(1)

            # Among positives, define:
            # boundary = boundary_mask_flatten[pos_inds] == 1
            # small_box = small_box_mask_flatten[pos_inds] == 1
            boundary_small_mask = boundary_mask_flatten[pos_inds] & small_box_mask_flatten[pos_inds]

            # boundary + large, etc.
            boundary_small_inds = pos_inds[boundary_small_mask]
            boundary_large_inds = pos_inds[(boundary_mask_flatten[pos_inds] == 1) & (small_box_mask_flatten[pos_inds] == 0)]
            non_boundary_inds = pos_inds[boundary_mask_flatten[pos_inds] == 0]

            # Decide your quotas
            total_pos = 256
            boundary_small_quota = int(total_pos * 0.4)  # e.g. 153
            boundary_large_quota = int(total_pos * 0.5)  # e.g. 51
            non_boundary_quota   = total_pos - boundary_small_quota - boundary_large_quota  # 52

            # 1) Sample boundary+small
            chosen_small, leftover_small = sample_inds(boundary_small_inds, boundary_small_quota)
            # Redistribute leftover_small among boundary_large and non_boundary
            boundary_large_quota += leftover_small  # let boundary_large get leftover

            # 2) Sample boundary+large
            chosen_b, leftover_b = sample_inds(boundary_large_inds, boundary_large_quota)
            # Redistribute leftover_b to non_boundary
            non_boundary_quota += leftover_b

            # 3) Sample non_boundary
            chosen_nb, leftover_nb = sample_inds(non_boundary_inds, non_boundary_quota)
            # leftover_nb is unused, but we've handled everything else

            chosen_pos_inds = torch.cat([chosen_small, chosen_b, chosen_nb], dim=0)

            cls_loss = focal_loss(box_cls_flatten, labels_flatten.float()) / max(pos_inds.numel(), 1.0)

            # Regression & centerness only for chosen_pos_inds
            box_regression_chosen = box_regression_flatten[chosen_pos_inds]
            reg_targets_chosen = reg_targets_flatten[chosen_pos_inds]
            centerness_chosen = centerness_flatten[chosen_pos_inds]
            centerness_targets_chosen = centerness_targets_flatten[chosen_pos_inds]

            sum_centerness_targets = centerness_targets_chosen.sum().clamp(min=1e-6)
            reg_loss = iou_loss(box_regression_chosen, reg_targets_chosen, centerness_chosen) / sum_centerness_targets
            centerness_loss = compute_centerness_loss(centerness_chosen, centerness_targets_chosen) / max(chosen_pos_inds.numel(), 1.0)
            '''
#--------------------- 
#Guided Sampling End...
#---------------------
#--------------------- 
#Orignal Loss Computing Start Here...
#---------------------
            
            # Find positive samples (locations with cavity)
            pos_inds = torch.nonzero(labels_flatten.int() > 0).squeeze(1)  # Indices where label > 0
            
            # Select positive samples for regression and centerness loss
            box_regression_flatten = box_regression_flatten[pos_inds] # 2
            reg_targets_flatten = reg_targets_flatten[pos_inds] # 2a
            centerness_flatten = centerness_flatten[pos_inds] # 3
            centerness_targets_flatten = centerness_targets_flatten[pos_inds] # 3a

            cls_loss = focal_loss(box_cls_flatten, labels_flatten.float()) / max(pos_inds.numel(), 1.0)
            
            if pos_inds.numel() > 0:
                # Compute centerness targets for positive samples
                #centerness_targets = compute_centerness_targets(reg_targets_flatten)  # [num_pos]
                sum_centerness_targets = centerness_targets_flatten.sum().clamp(min=1e-6)

                reg_loss = iou_loss(box_regression_flatten, reg_targets_flatten, centerness_targets_flatten) / sum_centerness_targets
                centerness_loss = compute_centerness_loss(centerness_flatten, centerness_targets_flatten) / max(pos_inds.numel(), 1.0)
            else:
                logger.debug(f"No positive samples in batch {batch_idx}. Skipping regression and centerness loss.")
                reg_loss = 0.0
                centerness_loss = 0.0
            
#--------------------- 
#Orignal Loss Computing End Here
#---------------------            
            total_cls_loss += cls_loss.item()
            total_reg_loss += reg_loss.item()
            total_centerness_loss += centerness_loss.item()   

            loss = cls_loss + reg_loss + centerness_loss
            train_loss += loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Log progress every 10 batches
            if (batch_idx + 1) % 10 == 0:# or batch_idx == len(train_dataloader) - 1:
                logger.info(f"Epoch {epoch + 1}, Batch {batch_idx + 1}/{len(train_dataloader)}: "
                            f"Loss: {loss.item():.4f}")

        epoch_loss = train_loss / len(train_dataloader)
        cls_epoch_loss = total_cls_loss / len(train_dataloader)
        reg_epoch_loss = total_reg_loss / len(train_dataloader)
        centerness_epoch_loss = total_centerness_loss / len(train_dataloader)

        logger.info(f"Epoch {epoch + 1}/{num_epochs}: "
                    f"Training Loss: {epoch_loss:.4f}, "
                    f"Classification Loss: {cls_epoch_loss:.4f}, "
                    f"Regression Loss: {reg_epoch_loss:.4f}, "
                    f"Centerness Loss: {centerness_epoch_loss:.4f}")
        
        with torch.no_grad():
            model.eval()
            
            all_detections = []
            all_box_labels = []
            all_class_labels = []           
            
            all_images = []
            #total_gt_boxes = 0  # Total ground-truth boxes count

            for images, targets in val_dataloader:
                img = images[0]

                images = images.to(device)
                cls_pred, reg_pred, centerness_pred = model(images)

                # Decode boxes and apply NMS
                detections = apply_nms(images.shape, cls_pred, reg_pred, centerness_pred, imgsz/output_size)
                
                # not necessary
                class_targets, box_targets, centerness_targets, boundary_mask, small_box_mask = generate_targets(
                    images.shape, targets, stride=imgsz/output_size, boundary_width=1, small_threshold=10)
                
                all_images.append(img)
                all_detections.extend(detections)
                bbox_list = []
                label_list = []
                for target in targets:
                    # Extract bounding boxes (convert normalized to absolute pixel values)
                    gt_boxes = target.bbox * torch.tensor([imgsz, imgsz, imgsz, imgsz], device=target.bbox.device)
                    
                    # Extract labels
                    gt_labels = target.get_field("labels")

                    # Append to lists
                    bbox_list.append(gt_boxes)  # List of numpy arrays (one per image)
                    label_list.append(gt_labels)  # List of numpy arrays (one per image)
                
                all_box_labels.extend(bbox_list)
                all_class_labels.extend(label_list)

            metrics = compute_metrics(all_detections, all_class_labels, all_box_labels, imgsz)
            avg_f1 = metrics['Overall']['F1'] #metrics.f1_score #compute_f1_score(metrics.precision, metrics.recall)
            # Log results
            logger.info(f"Overall Metrics:")
            logger.info(
                f"  Total Ground Truths: {metrics['Overall']['Total Ground Truth']}, "
                f"TP: {metrics['Overall']['TP']}, FP: {metrics['Overall']['FP']}, "
                f"Precision: {metrics['Overall']['Precision']:.4f}, Recall: {metrics['Overall']['Recall']:.4f}, "
                f"mAP: {metrics['Overall']['mAP']:.4f}, F1: {metrics['Overall']['F1']:.4f}"
            )

            logger.info(f"Small Cavity Metrics:")
            logger.info(
                f"  Total Small Ground Truths: {metrics['Small']['Total Ground Truth']}, "
                f"TP: {metrics['Small']['TP']}, FP: {metrics['Small']['FP']}, "
                f"Precision: {metrics['Small']['Precision']:.4f}, Recall: {metrics['Small']['Recall']:.4f}, "
                f"mAP: {metrics['Small']['mAP']:.4f}, F1: {metrics['Small']['F1']:.4f}"
            )

            logger.info(f"Medium Cavity Metrics:")
            logger.info(
                f"  Total Medium Ground Truths: {metrics['Medium']['Total Ground Truth']}, "
                f"TP: {metrics['Medium']['TP']}, FP: {metrics['Medium']['FP']}, "
                f"Precision: {metrics['Medium']['Precision']:.4f}, Recall: {metrics['Medium']['Recall']:.4f}, "
                f"mAP: {metrics['Medium']['mAP']:.4f}, F1: {metrics['Medium']['F1']:.4f}"
            )

            logger.info(f"Large Cavity Metrics:")
            logger.info(
                f"  Total Large Ground Truths: {metrics['Large']['Total Ground Truth']}, "
                f"TP: {metrics['Large']['TP']}, FP: {metrics['Large']['FP']}, "
                f"Precision: {metrics['Large']['Precision']:.4f}, Recall: {metrics['Large']['Recall']:.4f}, "
                f"mAP: {metrics['Large']['mAP']:.4f}, F1: {metrics['Large']['F1']:.4f}"
            )            
        '''
        if epoch % 10 == 0:
            visualize_boxes(all_images[0], all_detections[0], all_box_labels[0])'''
        # Save the model checkpoint if validation loss improves
        if epoch == 0 or avg_f1 > best_f1:
            best_f1 = avg_f1
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_f1': best_f1,
                'epoch': epoch
            }, os.path.join(log_dir, save_model_path))
            logger.info("Saved best model.")
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
            if no_improvement_epochs >= early_stopping_patience:
                logger.info(f"No improvement in validation loss for {no_improvement_epochs} epoch(s).")
                break

        scheduler.step()

if __name__ == "__main__":
    #train_model(train_dir="../data/composite_1/train", val_dir="../data/composite_1/val")

    parser = argparse.ArgumentParser(description="Train INRObjectDetection on synthetic cavity data")
    parser.add_argument("--train_dir", type=str, required=True, help="Path to training data")
    parser.add_argument("--val_dir", type=str, required=True, help="Path to validation data")
    parser.add_argument("--save_model_path", type=str, required=True)
    parser.add_argument("--save_log", type=str, required=True)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--output_size", type=int, default=256)
    
    args = parser.parse_args()

    train_model(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        save_model_path=args.save_model_path,
        save_log=args.save_log,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        imgsz=args.imgsz,
        output_size=args.output_size
    )
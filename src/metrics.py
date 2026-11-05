from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import os
import glob
import torch

from utils import Detection
from collections import defaultdict

@dataclass
class PascalVOCMetrics:
    total_ground_truth_detections: int
    true_positive_count: int
    false_positive_count: int
    recall: float
    precision: float
    mean_average_precision: float
    f1_score: float


def compute_metrics(
    detections: List[List[Detection]], class_labels: List[torch.Tensor], box_labels: List[torch.tensor], imgsz
):
    # TODO(Ross): support multiple classes
    ground_truth_boxes_by_image = []
    predicted_boxes_by_image = []
    predicted_scores_by_image = []

    for img_detections, img_class_labels, img_box_labels in zip(detections, class_labels, box_labels):
        predicted_boxes = []
        predicted_scores = []
        gt_boxes = []

        for detection in img_detections:
            predicted_boxes.append(detection.bbox)
            predicted_scores.append(detection.score)

        # for box_label in img_box_labels:
        for i in range(img_box_labels.shape[0]):
            gt_boxes.append(img_box_labels[i, :].numpy())

        ground_truth_boxes_by_image.append(gt_boxes)
        predicted_boxes_by_image.append(predicted_boxes)
        predicted_scores_by_image.append(predicted_scores)

    return compute_pascal_voc_metrics(
        ground_truth_boxes_by_image, predicted_boxes_by_image, predicted_scores_by_image, imgsz
    )


def compute_pascal_voc_metrics(
    ground_truth_boxes_by_image: List[List[np.ndarray]],
    predicted_boxes_by_image: List[List[np.ndarray]],
    predicted_scores_by_image: List[List[float]],
    imgsz = 1024,
    iou_threshold=0.5,
) -> Dict[str, float]:
    if (
        not len(ground_truth_boxes_by_image)
        == len(predicted_boxes_by_image)
        == len(predicted_scores_by_image)
    ):
        raise ValueError("expect same number of entries for each list")

    image_index_to_gt_boxes: Dict[int, np.ndarray] = {}

    total_boxes = 0
    for i, gt_boxes_for_image in enumerate(ground_truth_boxes_by_image):
        all_boxes = np.zeros((len(gt_boxes_for_image), 4))
        total_boxes += len(gt_boxes_for_image)
        for j, box in enumerate(gt_boxes_for_image):
            all_boxes[j, :] = box
        image_index_to_gt_boxes[i] = dict(bbox=all_boxes)

    all_image_indices = []
    all_boxes = []
    all_scores = []

    for i, (boxes, scores) in enumerate(zip(predicted_boxes_by_image, predicted_scores_by_image)):
        for score, box in zip(scores, boxes):
            all_image_indices.append(i)
            all_boxes.append(box)
            all_scores.append(score)

    if len(all_boxes) == 0:
        # TODO(Ross): This is technically not correct, if there are also no ground truth labels,
        # then the mAP should be 1.0
        # We should also consider the case where there are no ground truth boxes.
        return PascalVOCMetrics(
            total_ground_truth_detections=total_boxes,
            true_positive_count=0,
            false_positive_count=0,
            recall=[],
            precision=[],
            mean_average_precision=0.0,
            f1_score=0.0
        )

    detections = dict(
        image_ids=np.stack(all_image_indices), bbox=np.stack(all_boxes), confidence=np.stack(all_scores),
    )

    dct = voc_eval(image_index_to_gt_boxes, detections, iou_threshold, imgsz)
    return dct

def voc_ap(recall, precision, use_07_metric=False):
    """
    ap = voc_ap(recall, precision, [use_07_metric])
    Compute VOC AP given precision and recall.
    If use_07_metric is true, uses  the
    VOC 07 11 point method (default: False).
    Please make shure that recall and precison are sorted by scores.
    Args:
        recall: the shape of (n,) ndarray;
        precision: the shape of (n,) ndarray;
        use_07_metric: if true, the 11 points method will be used.
    Returns:
        the float number result of average precision.
    """
    if use_07_metric:
        # 11 point metric
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap = ap + p / 11.0
    else:
        # correct AP calculation
        # first append sentinel values at the end
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([0.0], precision, [0.0]))

        # compute the precision envelope
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

        # to calculate area under PR curve, look for points
        # where X axis (recall) changes value
        i = np.where(mrec[1:] != mrec[:-1])[0]

        # and sum (\Delta recall) * prec
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


def compute_overlaps(boxes, one_box):
    """
    iou = compute_overlaps(boxes, one_box)
    compute intersection over union of ndarray.
    The format of one_box is [xmin, ymin, xmax, ymax].
    Args:
        boxes: the (n, 4) shape ndarray, ground truth boundboxes;
        bb: the (4,) shape ndarray, detected boundboxes;
    Returns:
        a (n, ) shape ndarray.
    """
    # compute overlaps
    # intersection
    ixmin = np.maximum(boxes[:, 0], one_box[0])
    iymin = np.maximum(boxes[:, 1], one_box[1])
    ixmax = np.minimum(boxes[:, 2], one_box[2])
    iymax = np.minimum(boxes[:, 3], one_box[3])
    iw = np.maximum(ixmax - ixmin + 1.0, 0.0)
    ih = np.maximum(iymax - iymin + 1.0, 0.0)
    inters = iw * ih

    # union
    boxes_area = (boxes[:, 2] - boxes[:, 0] + 1.0) * (boxes[:, 3] - boxes[:, 1] + 1.0)
    one_box_area = (one_box[2] - one_box[0] + 1.0) * (one_box[3] - one_box[1] + 1.0)
    iou = inters / (one_box_area + boxes_area - inters)

    return iou


def voc_eval(class_recs: dict, detect: dict, iou_thresh: float = 0.5, imgsz: int = 1024, use_07_metric: bool = False):
    """
    recall, precision, ap = voc_eval(class_recs, detection,
                                [iou_thresh],
                                [use_07_metric])
    Top level function that does the PASCAL VOC evaluation.
    Please make sure that the class_recs only have one class annotations.
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    Args:
        class_recalls: recalls dict of a class
            class_recs[image_name]={'bbox': []}.
        detection: Path to annotations
            detection={'image_ids':[], bbox': [], 'confidence':[]}.
        [iou_thresh]: Overlap threshold (default = 0.5)
        [use_07_metric]: Whether to use VOC07's 11 point AP computation
            (default False)
    Returns:
        a dict of result including true_positive_number, false_positive_number,
        recall, precision and average_precision.
    Raises:
        TypeError: the data format is not np.ndarray.
    """
    # format data
    # class_rec data load
    # Define dynamic thresholds based on image size
    per_image_metrics = {}

    SMALL_THRESHOLD_RATIO = 0.001  # Example: Small cavities < 0.1% of image size
    LARGE_THRESHOLD_RATIO = 0.005  # Example: Large cavities > 0.5% of image size

    # Compute dynamic thresholds
    small_threshold = SMALL_THRESHOLD_RATIO * (imgsz * imgsz)
    large_threshold = LARGE_THRESHOLD_RATIO * (imgsz * imgsz)

    npos = 0
    small_npos, medium_npos, large_npos = 0, 0, 0  # Per-size ground truth counts

    for imagename in class_recs.keys():
        if not isinstance(class_recs[imagename]["bbox"], np.ndarray):
            raise TypeError
        gt_boxes = class_recs[imagename]["bbox"]
        npos += gt_boxes.shape[0]

        # Compute areas and categorize ground-truth cavities
        gt_areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        small_npos += np.sum(gt_areas < small_threshold)  # Small cavities
        medium_npos += np.sum((gt_areas >= small_threshold) & (gt_areas < large_threshold))  # Medium
        large_npos += np.sum(gt_areas >= large_threshold)  # Large

        class_recs[imagename]["det"] = [False] * gt_boxes.shape[0]

    # detections data load
    image_ids = detect["image_ids"]
    confidence = detect["confidence"]
    BB = detect["bbox"]

    if not isinstance(confidence, np.ndarray):
        raise TypeError
    if not isinstance(BB, np.ndarray):
        raise TypeError

    # sort by confidence
    sorted_ind = np.argsort(-confidence)
    BB = BB[sorted_ind, :]
    image_ids = [image_ids[x] for x in sorted_ind]

    # go down dets and mark TPs and FPs
    nd = len(image_ids)
    tp = np.zeros(nd)
    fp = np.zeros(nd)

    # Track TP and FP for small, medium, and large cavities
    small_tp, small_fp = np.zeros(nd), np.zeros(nd)
    medium_tp, medium_fp = np.zeros(nd), np.zeros(nd)
    large_tp, large_fp = np.zeros(nd), np.zeros(nd)

    for d in range(nd):
        R = class_recs[image_ids[d]]
        bb = BB[d, :].astype(float)
        iou_max = -np.inf
        BBGT = R["bbox"].astype(float)

        if BBGT.size > 0:
            overlaps = compute_overlaps(BBGT, bb)
            iou_max = np.max(overlaps)
            iou_max_index = np.argmax(overlaps)

        if iou_max > iou_thresh:
            if not R["det"][iou_max_index]:
                tp[d] = 1.0
                R["det"][iou_max_index] = 1
            else:
                fp[d] = 1.0
        else:
            fp[d] = 1.0

        gt_box = BBGT[iou_max_index]  # Matched ground truth box
        gt_area = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])  # Compute GT area

        if gt_area < small_threshold:
            small_tp[d] = tp[d]
            small_fp[d] = fp[d]
        elif gt_area < large_threshold:
            medium_tp[d] = tp[d]
            medium_fp[d] = fp[d]
        else:
            large_tp[d] = tp[d]
            large_fp[d] = fp[d]

    recall, precision, f1 = compute_pr(tp, fp, npos)
    small_recall, small_precision, small_f1 = compute_pr(small_tp, small_fp, small_npos)
    medium_recall, medium_precision, medium_f1 = compute_pr(medium_tp, medium_fp, medium_npos)
    large_recall, large_precision, large_f1 = compute_pr(large_tp, large_fp, large_npos)

    # Compute mean Average Precision (mAP)
    average_precision = voc_ap(recall, precision, use_07_metric)
    small_ap = voc_ap(small_recall, small_precision, use_07_metric)
    medium_ap = voc_ap(medium_recall, medium_precision, use_07_metric)
    large_ap = voc_ap(large_recall, large_precision, use_07_metric)
    ###
    per_image_metrics = {}
    image_detections = defaultdict(list)
    for idx, img_id in enumerate(image_ids):
        image_detections[img_id].append((BB[idx], confidence[idx], tp[idx], fp[idx]))

    for img_id, dets in image_detections.items():
        tps = np.array([t for _, _, t, _ in dets])
        fps = np.array([f for _, _, _, f in dets])

        tp_sum = np.sum(tps)
        fp_sum = np.sum(fps)
        gt_count = len(class_recs[img_id]["bbox"])

        img_recall = tp_sum / gt_count if gt_count > 0 else 0.0
        img_precision = tp_sum / (tp_sum + fp_sum + 1e-8)
        img_f1 = 2 * (img_precision * img_recall) / (img_precision + img_recall + 1e-8) if (img_precision + img_recall) > 0 else 0.0


        per_image_metrics[img_id] = {
            "precision": img_precision,
            "recall": img_recall,
            "f1": img_f1,
            "TP": int(tp_sum),
            "FP": int(fp_sum),
            "GT": int(gt_count)
        }
        
    # Collect per-image metrics
    all_precisions = [v["precision"] for v in per_image_metrics.values()]
    all_recalls = [v["recall"] for v in per_image_metrics.values()]
    all_f1s = [v["f1"] for v in per_image_metrics.values()]

    # Compute mean and standard deviation
    mean_precision = np.mean(all_precisions)
    std_precision = np.std(all_precisions)

    mean_recall = np.mean(all_recalls)
    std_recall = np.std(all_recalls)

    mean_f1 = np.mean(all_f1s)
    std_f1 = np.std(all_f1s)

    # Print out the summary
    print("Per-Image Metric Summary:")
    print(f"  Precision: {mean_precision:.4f} ± {std_precision:.4f}")
    print(f"  Recall:    {mean_recall:.4f} ± {std_recall:.4f}")
    print(f"  F1 Score:  {mean_f1:.4f} ± {std_f1:.4f}")
    ###
    return {
        "Overall": {
            "Total Ground Truth": npos, "TP": np.cumsum(tp)[-1], "FP": np.cumsum(fp)[-1], "Precision": precision[-1], "Recall": recall[-1], "F1": f1[-1], "mAP": average_precision
        },
        "Small": {
            "Total Ground Truth": small_npos, "TP": np.cumsum(small_tp)[-1], "FP": np.cumsum(small_fp)[-1], "Precision": small_precision[-1], "Recall": small_recall[-1], "F1": small_f1[-1], "mAP": small_ap
        },
        "Medium": {
            "Total Ground Truth": medium_npos, "TP": np.cumsum(medium_tp)[-1], "FP": np.cumsum(medium_fp)[-1], "Precision": medium_precision[-1], "Recall": medium_recall[-1], "F1": medium_f1[-1], "mAP": medium_ap
        },
        "Large": {
            "Total Ground Truth": large_npos, "TP": np.cumsum(large_tp)[-1], "FP": np.cumsum(large_fp)[-1], "Precision": large_precision[-1], "Recall": large_recall[-1], "F1": large_f1[-1], "mAP": large_ap
        },
    }

    '''
    # compute precision recall
    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    true_positive_number = tp[-1]
    false_positive_number = fp[-1]
    false_negative_number = npos - true_positive_number

    recall = tp / float(npos)
    # avoid divide by zero in case the first detection matches a difficult ground truth
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    average_precision = voc_ap(recall, precision, use_07_metric)

    # Compute F1-score
    if precision[-1] + recall[-1] > 0:
        f1_score = 2 * (precision[-1] * recall[-1]) / (precision[-1] + recall[-1])
    else:
        f1_score = 0.0  # Avoid division by zero

    result = {}
    result["true_positive_number"] = true_positive_number
    result["false_positive_number"] = false_positive_number
    result["recall_per_class"] = recall
    result["precision_per_class"] = precision
    result["average_precision"] = average_precision
    result["precision"] = precision[-1]
    result["recall"] = recall[-1]
    result["f1_score"] = f1_score
    return result
    '''

# Compute precision and recall for overall, small, medium, and large
def compute_pr(tp, fp, npos):
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / float(npos) if npos > 0 else np.zeros_like(tp)
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    f1 = (2 * precision * recall) / np.maximum(precision + recall, np.finfo(np.float64).eps)
    return recall, precision, f1

def voc_eval_files(class_recs_dir, detect_file, label_id, iou_thresh=0.5, use_07_metric=False):
    """
    recall, precision, ap = voc_eval(class_recs, detection,
                                [iou_thresh],
                                [use_07_metric])
    Top level function that does the PASCAL VOC evaluation.
    Please make sure that the class_recs only have one class annotations.
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    Args:
        class_recalls: recalls dict of a class
            class_recs[image_name]={'bbox': []}.
        detection: Path to annotations
            detection={'image_ids':[], bbox': [], 'confidence':[]}.
        [iou_thresh]: Overlap threshold (default = 0.5)
        [use_07_metric]: Whether to use VOC07's 11 point AP computation
            (default False)
    Returns:
        a dict of result including true_positive_number, false_positive_number,
        recall, precision and average_precision.
    Raises:
        IOError: can not find the path.
    """
    if not os.path.exists(class_recs_dir):
        raise IOError
    if not os.path.exists(detect_file):
        raise IOError

    class_recs = {}
    recs_list = glob.glob(os.path.join(class_recs_dir, "*.txt"))
    for path in recs_list:
        image_id = os.path.basename(path)[:-4]
        with open(path) as f:
            data = f.read().strip().split("\n")
            bboxes = []
            for line in data:
                label, xmin, ymin, xmax, ymax = line.strip().split(" ")
                if label == str(label_id):
                    bboxes.append([xmin, ymin, xmax, ymax])
            bboxes = np.array(bboxes)
            class_recs[image_id] = {"bbox": bboxes}

    detection = {"image_ids": [], "bbox": [], "confidence": []}
    with open(detect_file) as f:
        data = f.read().strip().split("\n")
        for line in data:
            image_id, confidence, xmin, ymin, xmax, ymax = line.strip().split()
            detection["image_ids"].append(image_id)
            detection["confidence"].append(confidence)
            detection["bbox"].append([xmin, ymin, xmax, ymax])
    detection["image_ids"] = np.array(detection["image_ids"])
    detection["confidence"] = np.array(detection["confidence"])
    detection["bbox"] = np.array(detection["bbox"])

    result = voc_eval(class_recs, detection, iou_thresh=iou_thresh, use_07_metric=use_07_metric)
    return result
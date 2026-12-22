import numpy as np
import torch

from ...ops.iou3d_nms import iou3d_nms_utils


def class_agnostic_nms(box_scores, box_preds, nms_config, score_thresh=None):
    src_box_scores = box_scores
    if score_thresh is not None:
        scores_mask = (box_scores >= score_thresh)
        box_scores = box_scores[scores_mask]
        box_preds = box_preds[scores_mask]

    selected = []
    if box_scores.shape[0] > 0:
        box_scores_nms, indices = torch.topk(box_scores, k=min(nms_config.NMS_PRE_MAXSIZE, box_scores.shape[0]))
        boxes_for_nms = box_preds[indices]
        if nms_config.NMS_TYPE == 'soft_nms':
            keep_idx, soft_scores = soft_nms(boxes_for_nms[:, 0:7], box_scores_nms, nms_config)
            soft_scores = soft_scores[:nms_config.NMS_POST_MAXSIZE]
        else:
            keep_idx, selected_scores = getattr(iou3d_nms_utils, nms_config.NMS_TYPE)(
                    boxes_for_nms[:, 0:7], box_scores_nms, nms_config.NMS_THRESH, **nms_config
            )
        selected = indices[keep_idx[:nms_config.NMS_POST_MAXSIZE]]

    if score_thresh is not None:
        original_idxs = scores_mask.nonzero().view(-1)
        selected = original_idxs[selected]
    if nms_config.NMS_TYPE == 'soft_nms':  # decayed scores (empty selection: plain indexing below gives (0,))
        return selected, (soft_scores if len(selected) > 0 else src_box_scores[selected])
    return selected, src_box_scores[selected]


def soft_nms(boxes, scores, nms_config):
    """Soft-NMS (Bodla et al. 2017) with rotated IoU. boxes (N, 7), scores (N,) sorted or not.
    nms_config keys: SOFT_NMS_METHOD 'gaussian' (s *= exp(-iou^2 / SIGMA)) | 'linear' (s *= 1 - iou if iou > NMS_THRESH),
    SOFT_NMS_SIGMA (0.5), SOFT_NMS_IOU 'bev' (boxes_iou_bev, like nms_gpu) | '3d', SOFT_NMS_MIN_SCORE (0.001; boxes
    decayed below it are dropped). Returns keep (K,) indices into boxes ordered by decayed score, and those scores."""
    method = nms_config.get('SOFT_NMS_METHOD', 'gaussian')
    sigma = nms_config.get('SOFT_NMS_SIGMA', 0.5)
    min_score = nms_config.get('SOFT_NMS_MIN_SCORE', 0.001)
    iou_fn = iou3d_nms_utils.boxes_iou3d_gpu if nms_config.get('SOFT_NMS_IOU', 'bev') == '3d' else iou3d_nms_utils.boxes_iou_bev
    iou = iou_fn(boxes, boxes).cpu().numpy()
    s = scores.detach().cpu().numpy().astype(np.float64).copy()
    n = len(s)
    alive = np.ones(n, dtype=bool)
    keep, keep_scores = [], []
    for _ in range(n):
        cand = np.where(alive)[0]
        if len(cand) == 0:
            break
        i = cand[np.argmax(s[cand])]
        if s[i] < min_score:
            break
        keep.append(i); keep_scores.append(s[i]); alive[i] = False
        rest = np.where(alive)[0]
        o = iou[i, rest]
        if method == 'linear':
            s[rest] *= np.where(o > nms_config.NMS_THRESH, 1 - o, 1.0)
        else:
            s[rest] *= np.exp(-o ** 2 / sigma)
    keep = torch.as_tensor(np.array(keep, dtype=np.int64), device=boxes.device)
    keep_scores = torch.as_tensor(np.array(keep_scores), dtype=scores.dtype, device=boxes.device)
    return keep, keep_scores


def multi_classes_nms(cls_scores, box_preds, nms_config, score_thresh=None):
    """
    Args:
        cls_scores: (N, num_class)
        box_preds: (N, 7 + C)
        nms_config:
        score_thresh:

    Returns:

    """
    pred_scores, pred_labels, pred_boxes = [], [], []
    for k in range(cls_scores.shape[1]):
        if score_thresh is not None:
            scores_mask = (cls_scores[:, k] >= score_thresh)
            box_scores = cls_scores[scores_mask, k]
            cur_box_preds = box_preds[scores_mask]
        else:
            box_scores = cls_scores[:, k]

        selected = []
        if box_scores.shape[0] > 0:
            box_scores_nms, indices = torch.topk(box_scores, k=min(nms_config.NMS_PRE_MAXSIZE, box_scores.shape[0]))
            boxes_for_nms = cur_box_preds[indices]
            keep_idx, selected_scores = getattr(iou3d_nms_utils, nms_config.NMS_TYPE)(
                    boxes_for_nms[:, 0:7], box_scores_nms, nms_config.NMS_THRESH, **nms_config
            )
            selected = indices[keep_idx[:nms_config.NMS_POST_MAXSIZE]]

        pred_scores.append(box_scores[selected])
        pred_labels.append(box_scores.new_ones(len(selected)).long() * k)
        pred_boxes.append(cur_box_preds[selected])

    pred_scores = torch.cat(pred_scores, dim=0)
    pred_labels = torch.cat(pred_labels, dim=0)
    pred_boxes = torch.cat(pred_boxes, dim=0)

    return pred_scores, pred_labels, pred_boxes

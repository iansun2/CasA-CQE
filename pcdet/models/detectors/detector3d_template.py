import os

import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict
from ...utils.spconv_utils import find_all_spconv_keys
from ...ops.iou3d_nms import iou3d_nms_utils
from .. import backbones_2d, backbones_3d, dense_heads, roi_heads
from ..backbones_2d import map_to_bev
from ..backbones_3d import pfe, vfe
from ..model_utils import model_nms_utils

class Detector3DTemplate(nn.Module):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_class = num_class
        self.dataset = dataset
        self.class_names = dataset.class_names
        self.register_buffer('global_step', torch.LongTensor(1).zero_())

        self.module_topology = [
            'vfe', 'backbone_3d', 'map_to_bev_module',
            'backbone_2d', 'dense_head', 'pfe', 'point_head', 'roi_head'
        ]
        self.num_frames=dataset.num_frames

        self.test_filp=dataset.test_flip

    @property
    def mode(self):
        return 'TRAIN' if self.training else 'TEST'

    def update_global_step(self):
        self.global_step += 1

    def build_networks(self):
        model_info_dict = {
            'module_list': [],
            'num_rawpoint_features': self.dataset.point_feature_encoder.num_point_features,
            'num_point_features': self.dataset.point_feature_encoder.num_point_features,
            'grid_size': self.dataset.grid_size,
            'point_cloud_range': self.dataset.point_cloud_range,
            'voxel_size': self.dataset.voxel_size
        }
        for module_name in self.module_topology:
            module, model_info_dict = getattr(self, 'build_%s' % module_name)(
                model_info_dict=model_info_dict
            )
            self.add_module(module_name, module)
        return model_info_dict['module_list']

    def build_vfe(self, model_info_dict):
        if self.model_cfg.get('VFE', None) is None:
            return None, model_info_dict

        vfe_module = vfe.__all__[self.model_cfg.VFE.NAME](
            model_cfg=self.model_cfg.VFE,
            num_point_features=model_info_dict['num_rawpoint_features'],
            point_cloud_range=model_info_dict['point_cloud_range'],
            voxel_size=model_info_dict['voxel_size'],
            num_frames=self.num_frames
        )
        model_info_dict['num_point_features'] = vfe_module.get_output_feature_dim()
        model_info_dict['module_list'].append(vfe_module)
        return vfe_module, model_info_dict

    def build_backbone_3d(self, model_info_dict):
        if self.model_cfg.get('BACKBONE_3D', None) is None:
            return None, model_info_dict

        backbone_3d_module = backbones_3d.__all__[self.model_cfg.BACKBONE_3D.NAME](
            model_cfg=self.model_cfg.BACKBONE_3D,
            input_channels=model_info_dict['num_point_features'],
            grid_size=model_info_dict['grid_size'],
            num_frames=self.num_frames,
            voxel_size=model_info_dict['voxel_size'],
            point_cloud_range=model_info_dict['point_cloud_range']
        )
        model_info_dict['module_list'].append(backbone_3d_module)
        model_info_dict['num_point_features'] = backbone_3d_module.num_point_features
        return backbone_3d_module, model_info_dict

    def build_map_to_bev_module(self, model_info_dict):
        if self.model_cfg.get('MAP_TO_BEV', None) is None:
            return None, model_info_dict

        map_to_bev_module = map_to_bev.__all__[self.model_cfg.MAP_TO_BEV.NAME](
            model_cfg=self.model_cfg.MAP_TO_BEV,
            grid_size=model_info_dict['grid_size'],
            num_frames=self.num_frames,
        )
        model_info_dict['module_list'].append(map_to_bev_module)
        model_info_dict['num_bev_features'] = map_to_bev_module.num_bev_features
        return map_to_bev_module, model_info_dict

    def build_backbone_2d(self, model_info_dict):
        if self.model_cfg.get('BACKBONE_2D', None) is None:
            return None, model_info_dict

        if 'num_temporal_features' in model_info_dict:
            chan=model_info_dict['num_temporal_features']
        else:
            chan=model_info_dict['num_bev_features']

        backbone_2d_module = backbones_2d.__all__[self.model_cfg.BACKBONE_2D.NAME](
            model_cfg=self.model_cfg.BACKBONE_2D,
            input_channels=chan,
            num_frames=self.num_frames
        )
        model_info_dict['module_list'].append(backbone_2d_module)
        model_info_dict['num_bev_features'] = backbone_2d_module.num_bev_features
        return backbone_2d_module, model_info_dict

    def build_pfe(self, model_info_dict):
        if self.model_cfg.get('PFE', None) is None:
            return None, model_info_dict

        pfe_module = pfe.__all__[self.model_cfg.PFE.NAME](
            model_cfg=self.model_cfg.PFE,
            voxel_size=model_info_dict['voxel_size'],
            num_frames=self.num_frames,
            point_cloud_range=model_info_dict['point_cloud_range'],
            num_bev_features=model_info_dict['num_bev_features'],
            num_rawpoint_features=model_info_dict['num_rawpoint_features']
        )
        model_info_dict['module_list'].append(pfe_module)

        if type(model_info_dict['num_point_features']) is dict:
            model_info_dict['num_point_features'].update({"points_bev": pfe_module.num_point_features})
        else:
            model_info_dict['num_point_features'] = pfe_module.num_point_features
        model_info_dict['num_point_features_before_fusion'] = pfe_module.num_point_features_before_fusion
        return pfe_module, model_info_dict

    def build_dense_head(self, model_info_dict):
        if self.model_cfg.get('DENSE_HEAD', None) is None:
            return None, model_info_dict
        dense_head_module = dense_heads.__all__[self.model_cfg.DENSE_HEAD.NAME](
            model_cfg=self.model_cfg.DENSE_HEAD,
            input_channels=model_info_dict['num_bev_features'],
            num_class=self.num_class if not self.model_cfg.DENSE_HEAD.CLASS_AGNOSTIC else 1,
            class_names=self.class_names,
            num_frames=self.num_frames,
            grid_size=model_info_dict['grid_size'],
            point_cloud_range=model_info_dict['point_cloud_range'],
            predict_boxes_when_training=self.model_cfg.get('ROI_HEAD', False),
            voxel_size = model_info_dict.get('voxel_size', False)
        )
        model_info_dict['module_list'].append(dense_head_module)
        return dense_head_module, model_info_dict

    def build_point_head(self, model_info_dict):
        if self.model_cfg.get('POINT_HEAD', None) is None:
            return None, model_info_dict

        if self.model_cfg.POINT_HEAD.get('USE_POINT_FEATURES_BEFORE_FUSION', False):
            num_point_features = model_info_dict['num_point_features_before_fusion']
        else:
            num_point_features = model_info_dict['num_point_features']

        point_head_module = dense_heads.__all__[self.model_cfg.POINT_HEAD.NAME](
            model_cfg=self.model_cfg.POINT_HEAD,
            input_channels=num_point_features,
            num_class=self.num_class if not self.model_cfg.POINT_HEAD.CLASS_AGNOSTIC else 1,
            predict_boxes_when_training=self.model_cfg.get('ROI_HEAD', False)
        )

        model_info_dict['module_list'].append(point_head_module)
        return point_head_module, model_info_dict

    def build_roi_head(self, model_info_dict):
        if self.model_cfg.get('ROI_HEAD', None) is None:
            return None, model_info_dict
        point_head_module = roi_heads.__all__[self.model_cfg.ROI_HEAD.NAME](
            model_cfg=self.model_cfg.ROI_HEAD,
            num_frames=self.num_frames,
            input_channels=model_info_dict['num_point_features'],
            point_cloud_range=model_info_dict['point_cloud_range'],
            voxel_size=model_info_dict['voxel_size'],
            num_class=self.num_class if not self.model_cfg.ROI_HEAD.CLASS_AGNOSTIC else 1,
        )

        model_info_dict['module_list'].append(point_head_module)
        return point_head_module, model_info_dict

    def forward(self, **kwargs):
        raise NotImplementedError

    @staticmethod
    def box_voting(final_boxes, final_labels, box_preds, scores, labels, cfg, score_thresh, box_var=None):
        """Replace each kept box by a weighted mean of same-class candidates overlapping it
        (3D IoU >= IOU_THRESH). weight = score * exp(-(1-IoU)^2 / SIGMA) [/ var if box_var given].
        The yaw of each candidate is first flipped by pi to agree with the kept box."""
        keep = scores >= score_thresh
        cand, cs, cl = box_preds[keep, :7], scores[keep], labels[keep]
        if cand.shape[0] == 0:
            return final_boxes
        iou = iou3d_nms_utils.boxes_iou3d_gpu(final_boxes[:, :7], cand)  # (K, M)
        thr = cfg.IOU_THRESH
        if cfg.get('IOU_THRESH_PER_CLASS', None) is not None:  # [car, ped, cyc], indexed by the kept box's label
            thr = torch.as_tensor(cfg.IOU_THRESH_PER_CLASS, device=iou.device, dtype=iou.dtype)[final_labels.long() - 1][:, None]
        valid = (iou >= thr) & (final_labels[:, None] == cl[None, :])
        w = cs[None, :] * torch.exp(-(1 - iou) ** 2 / cfg.get('SIGMA', 0.025)) * valid.float()  # (K, M)
        dyaw = cand[None, :, 6] - final_boxes[:, None, 6]
        dyaw = (dyaw + np.pi / 2) % np.pi - np.pi / 2  # residual in [-pi/2, pi/2)
        out = final_boxes.clone()
        if box_var is not None:
            wv = w[:, :, None] / box_var[keep][None, :, :7].clamp(min=1e-4)  # per-parameter weights
        else:
            wv = w[:, :, None].expand(-1, -1, 7)
        norm = wv.sum(1).clamp(min=1e-6)  # (K, 7)
        out[:, :6] = (wv[..., :6] * cand[None, :, :6]).sum(1) / norm[:, :6]
        out[:, 6] = final_boxes[:, 6] + (wv[..., 6] * dyaw).sum(1) / norm[:, 6]
        has = valid.any(1)
        return torch.where(has[:, None], out, final_boxes)

    def per_class_nms(self, scores, box_preds, labels, nms_config, score_thresh):
        """class_agnostic_nms run separately on the boxes of each label (1..num_class), so boxes of different classes never
        suppress each other. NMS_THRESH_PER_CLASS [car, ped, cyc] (optional) replaces NMS_THRESH per class; NMS_TYPE (incl.
        soft_nms) applies to every class. Output is sorted by score and capped at NMS_POST_MAXSIZE."""
        thr = nms_config.get('NMS_THRESH_PER_CLASS', None)
        sel, sc = [], []
        for k in range(1, self.num_class + 1):
            idx = (labels == k).nonzero().view(-1)
            if idx.numel() == 0:
                continue
            cfg_k = EasyDict(dict(nms_config))
            if thr is not None:
                cfg_k.NMS_THRESH = thr[k - 1]
            s_k, sc_k = model_nms_utils.class_agnostic_nms(scores[idx], box_preds[idx], cfg_k, score_thresh=score_thresh)
            if len(s_k) > 0:
                sel.append(idx[s_k]); sc.append(sc_k)
        if not sel:
            return labels.new_zeros(0), scores.new_zeros(0)
        sel, sc = torch.cat(sel), torch.cat(sc)
        order = torch.argsort(sc, descending=True)[:nms_config.NMS_POST_MAXSIZE]
        return sel[order], sc[order]

    @staticmethod
    def rescore(scores, batch_dict, batch_mask, cfg):
        """Inference-only rescoring (a7).
        RPN_WEIGHT a: score = rcnn^(1-a) * rpn^a, rpn = CenterHead score of the box's proposal ('rpn_scores',
        set by CasA_V_DAT at eval time and cached by post_replay.py infer); a = 0.5 is CenterPoint's two-stage
        score fusion sqrt(rpn * rcnn) (Yin et al., CVPR 2021).
        MIN_POINTS k: boxes with fewer than k LiDAR points inside ('box_num_points', post_replay.py caches only) get score 0."""
        a = cfg.get('RPN_WEIGHT', 0.0)
        if a > 0:
            assert 'rpn_scores' in batch_dict, 'RESCORE.RPN_WEIGHT needs rpn_scores (CasA_V_DAT ROI head, or a post_replay.py cache from 2026-10-21 on)'
            rpn = batch_dict['rpn_scores'][batch_mask].clamp(min=1e-6)
            scores = scores.clamp(min=1e-6) ** (1 - a) * rpn ** a
        k = cfg.get('MIN_POINTS', 0)
        if k > 0:
            assert 'box_num_points' in batch_dict, 'RESCORE.MIN_POINTS needs box_num_points (re-run post_replay.py infer)'
            scores = scores * (batch_dict['box_num_points'][batch_mask] >= k).float()
        return scores

    def cascade_quality(self, batch_dict, index, selected, box_preds, boxes, scores, labels, cfg, cand=None):
        """Re-scores the final detections of frame `index` with the cascade-aware quality net
        (model_utils/cascade_quality.py). cfg.DUMP: keep the scores and append features + targets to self.cq_records
        (tools/cqe_dump.py dump). The net is a plain attribute, not a submodule: it is trained separately and
        lives outside the detector's state_dict and optimizer."""
        from ..model_utils import cascade_quality as cq
        if getattr(self, '_cq', None) is None:
            # CKPT: one net, or a list = ensemble (mean of the fused scores, e.g. several fit seeds)
            ckpts = [None] if cfg.get('DUMP', False) else (cfg.CKPT if isinstance(cfg.CKPT, list) else [cfg.CKPT])
            nets = []
            for ck in ckpts:
                net, groups = cq.build_net(cfg, self.num_class, batch_dict['stage_scores'].shape[0])
                if ck is not None:
                    net.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'])
                nets.append(net.to(boxes.device).eval())
            self._cq = (nets, groups)
            self.cq_records = []
        nets, groups = self._cq
        pts = batch_dict['points']
        cascade = {'rpn': batch_dict['rpn_scores'][index][selected],
                   'stage_scores': batch_dict['stage_scores'][:, index][:, selected],
                   'stage_boxes': batch_dict['stage_boxes'][:, index][:, selected],
                   'proposals': batch_dict['rpn_rois'][index][selected], 'selected': box_preds[selected]}
        frame_pts = pts[pts[:, 0] == index, 1:]
        bp = cq.box_points(frame_pts, boxes[:, :7], sample=cfg.get('RAW_PTS_SAMPLE', 'random')) \
            if {'inten', 'edge', 'vert', 'geo', 'pn', 'pnx'} & set(groups) else None
        feats = cq.instance_features(groups, self.num_class, boxes[:, :7], scores, labels, frame_pts, cascade, bp)
        if cfg.get('DUMP', False):
            iou, tp = cq.targets(boxes, labels, batch_dict['gt_boxes'][index], cfg.IOU_THRESH)
            rec = {'frame_id': batch_dict['frame_id'][index], 'feats': feats.cpu(),
                   'boxes': boxes[:, :7].cpu(), 'labels': labels.cpu(), 'scores': scores.cpu(),
                   'iou': iou.cpu(), 'tp': tp.cpu()}
            if cfg.get('DUMP_RAW', False):  # every raw signal, for offline feature research (tools/cqe_research.py)
                cls_all, lab_all, thr = cand
                keep = cls_all >= thr
                rec.update({k: v.cpu() for k, v in cascade.items()})
                rec.update({'cand_boxes': box_preds[keep, :7].cpu(), 'cand_scores': cls_all[keep].cpu(),
                            'cand_labels': lab_all[keep].cpu(),
                            'roi_feat': batch_dict['roi_feat'][index][selected].half().cpu()})
                rec['pts'], rec['pts_n'] = cq.box_points(pts[pts[:, 0] == index, 1:], boxes[:, :7],
                                                         cfg.get('RAW_PTS', 256), sample=cfg.get('RAW_PTS_SAMPLE', 'random'))
            self.cq_records.append(rec)
            return scores
        outs = []
        for net in nets:
            if isinstance(net, cq.PNQualityNet):
                logit, _ = net(feats, boxes[:, :7], labels, *bp)
            else:
                logit, _ = net(feats, boxes[:, :7], labels)
            outs.append(cq.fuse_score(scores, logit, cfg.get('SCORE_WEIGHT', 1.0)))
        out = torch.stack(outs).mean(0)
        if cfg.get('CLASSES', None) is not None:  # re-score only these labels (1-based); the rest keep the detector score
            out = torch.where(torch.isin(labels, labels.new_tensor(cfg.CLASSES)), out, scores)
        return out

    def post_processing(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size:
                batch_cls_preds: (B, num_boxes, num_classes | 1) or (N1+N2+..., num_classes | 1)
                                or [(B, num_boxes, num_class1), (B, num_boxes, num_class2) ...]
                multihead_label_mapping: [(num_class1), (num_class2), ...]
                batch_box_preds: (B, num_boxes, 7+C) or (N1+N2+..., 7+C)
                cls_preds_normalized: indicate whether batch_cls_preds is normalized
                batch_index: optional (N1+N2+...)
                has_class_labels: True/False
                roi_labels: (B, num_rois)  1 .. num_classes
                batch_pred_labels: (B, num_boxes, 1)
        Returns:

        """
        post_process_cfg = self.model_cfg.POST_PROCESSING
        batch_size = batch_dict['batch_size']
        recall_dict = {}
        pred_dicts = []
        for index in range(batch_size):
            if batch_dict.get('batch_index', None) is not None:
                assert batch_dict['batch_box_preds'].shape.__len__() == 2
                batch_mask = (batch_dict['batch_index'] == index)
            else:
                assert batch_dict['batch_box_preds'].shape.__len__() == 3
                batch_mask = index

            box_preds = batch_dict['batch_box_preds'][batch_mask]


            if not isinstance(batch_dict['batch_cls_preds'], list):
                cls_preds = batch_dict['batch_cls_preds'][batch_mask]

                src_cls_preds = cls_preds
                assert cls_preds.shape[1] in [1, self.num_class]

                if not batch_dict['cls_preds_normalized']:
                    cls_preds = torch.sigmoid(cls_preds)
            else:
                cls_preds = [x[batch_mask] for x in batch_dict['batch_cls_preds']]
                src_cls_preds = cls_preds
                if not batch_dict['cls_preds_normalized']:
                    cls_preds = [torch.sigmoid(x) for x in cls_preds]

            if post_process_cfg.NMS_CONFIG.MULTI_CLASSES_NMS:
                if not isinstance(cls_preds, list):
                    cls_preds = [cls_preds]
                    multihead_label_mapping = [torch.arange(1, self.num_class, device=cls_preds[0].device)]
                else:
                    multihead_label_mapping = batch_dict['multihead_label_mapping']

                cur_start_idx = 0
                pred_scores, pred_labels, pred_boxes = [], [], []
                for cur_cls_preds, cur_label_mapping in zip(cls_preds, multihead_label_mapping):
                    assert cur_cls_preds.shape[1] == len(cur_label_mapping)
                    cur_box_preds = box_preds[cur_start_idx: cur_start_idx + cur_cls_preds.shape[0]]
                    cur_pred_scores, cur_pred_labels, cur_pred_boxes = model_nms_utils.multi_classes_nms(
                        cls_scores=cur_cls_preds, box_preds=cur_box_preds,
                        nms_config=post_process_cfg.NMS_CONFIG,
                        score_thresh=post_process_cfg.SCORE_THRESH
                    )
                    cur_pred_labels = cur_label_mapping[cur_pred_labels]
                    pred_scores.append(cur_pred_scores)
                    pred_labels.append(cur_pred_labels)
                    pred_boxes.append(cur_pred_boxes)
                    cur_start_idx += cur_cls_preds.shape[0]

                final_scores = torch.cat(pred_scores, dim=0)
                final_labels = torch.cat(pred_labels, dim=0)
                final_boxes = torch.cat(pred_boxes, dim=0)
            else:
                cls_preds, label_preds = torch.max(cls_preds, dim=-1)
                if batch_dict.get('has_class_labels', False):
                    label_key = 'roi_labels' if 'roi_labels' in batch_dict else 'batch_pred_labels'
                    label_preds = batch_dict[label_key][index]
                else:
                    label_preds = label_preds + 1
                beta = post_process_cfg.get('VAR_SCORE_BETA', 0.0)
                if beta > 0 and 'batch_box_var' in batch_dict:
                    # uncertainty-aware quality: down-weight boxes with a large predicted std
                    box_std = batch_dict['batch_box_var'][batch_mask][:, :7].sqrt().mean(-1)
                    cls_preds = cls_preds * torch.exp(-beta * box_std)
                if post_process_cfg.get('RESCORE', None) is not None:
                    cls_preds = self.rescore(cls_preds, batch_dict, batch_mask, post_process_cfg.RESCORE)
                if post_process_cfg.NMS_CONFIG.get('PER_CLASS', False):
                    selected, selected_scores = self.per_class_nms(
                        cls_preds, box_preds, label_preds, post_process_cfg.NMS_CONFIG, post_process_cfg.SCORE_THRESH)
                else:
                    selected, selected_scores = model_nms_utils.class_agnostic_nms(
                        box_scores=cls_preds, box_preds=box_preds,
                        nms_config=post_process_cfg.NMS_CONFIG,
                        score_thresh=post_process_cfg.SCORE_THRESH
                    )

                if post_process_cfg.OUTPUT_RAW_SCORE:
                    max_cls_preds, _ = torch.max(src_cls_preds, dim=-1)
                    selected_scores = max_cls_preds[selected]

                final_scores = selected_scores
                final_labels = label_preds[selected]
                final_boxes = box_preds[selected]

                voting_cfg = post_process_cfg.get('BOX_VOTING', None)
                if voting_cfg is not None and voting_cfg.get('ENABLED', True) and final_boxes.shape[0] > 0:
                    final_boxes = self.box_voting(final_boxes, final_labels, box_preds, cls_preds, label_preds,
                                                  voting_cfg, post_process_cfg.SCORE_THRESH,
                                                  batch_dict['batch_box_var'][batch_mask] if 'batch_box_var' in batch_dict else None)

                cq_cfg = post_process_cfg.get('CASCADE_QUALITY', None)
                if cq_cfg is not None and cq_cfg.get('ENABLED', True) and final_boxes.shape[0] > 0:
                    final_scores = self.cascade_quality(batch_dict, index, selected, box_preds, final_boxes,
                                                        final_scores, final_labels, cq_cfg,
                                                        cand=(cls_preds, label_preds, post_process_cfg.SCORE_THRESH))


            recall_dict = self.generate_recall_record(
                box_preds=final_boxes,# if 'rois' not in batch_dict else src_box_preds,
                recall_dict=recall_dict, batch_index=index, data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST
            )

            record_dict = {
                'pred_boxes': final_boxes,
                'pred_scores': final_scores,
                'pred_labels': final_labels
            }


            pred_dicts.append(record_dict)

        return pred_dicts, recall_dict

    @staticmethod
    def generate_recall_record(box_preds, recall_dict, batch_index, data_dict=None, thresh_list=None):
        if 'gt_boxes' not in data_dict:
            return recall_dict

        rois = data_dict['rois'][batch_index] if 'rois' in data_dict else None
        gt_boxes = data_dict['gt_boxes'][batch_index]

        if recall_dict.__len__() == 0:
            recall_dict = {'gt': 0}
            for cur_thresh in thresh_list:
                recall_dict['roi_%s' % (str(cur_thresh))] = 0
                recall_dict['rcnn_%s' % (str(cur_thresh))] = 0

        cur_gt = gt_boxes
        k = cur_gt.__len__() - 1
        while k > 0 and cur_gt[k].sum() == 0:
            k -= 1
        cur_gt = cur_gt[:k + 1]

        if cur_gt.shape[0] > 0:
            if box_preds.shape[0] > 0:
                iou3d_rcnn = iou3d_nms_utils.boxes_iou3d_gpu(box_preds[:, 0:7], cur_gt[:, 0:7])
            else:
                iou3d_rcnn = torch.zeros((0, cur_gt.shape[0]))

            if rois is not None:
                iou3d_roi = iou3d_nms_utils.boxes_iou3d_gpu(rois[:, 0:7], cur_gt[:, 0:7])

            for cur_thresh in thresh_list:
                if iou3d_rcnn.shape[0] == 0:
                    recall_dict['rcnn_%s' % str(cur_thresh)] += 0
                else:
                    rcnn_recalled = (iou3d_rcnn.max(dim=0)[0] > cur_thresh).sum().item()
                    recall_dict['rcnn_%s' % str(cur_thresh)] += rcnn_recalled
                if rois is not None:
                    roi_recalled = (iou3d_roi.max(dim=0)[0] > cur_thresh).sum().item()
                    recall_dict['roi_%s' % str(cur_thresh)] += roi_recalled

            recall_dict['gt'] += cur_gt.shape[0]
        else:
            gt_iou = box_preds.new_zeros(box_preds.shape[0])
        return recall_dict

    def _load_state_dict(self, model_state_disk, *, strict=True):
        state_dict = self.state_dict()  # local cache of state_dict

        spconv_keys = find_all_spconv_keys(self)

        update_model_state = {}
        for key, val in model_state_disk.items():

            if key in spconv_keys and key in state_dict and state_dict[key].shape != val.shape:

                # with different spconv versions, we need to adapt weight shapes for spconv blocks
                # adapt spconv weights from version 1.x to version 2.x if you used weights from spconv 1.x

                val_native = val.transpose(-1, -2)  # (k1, k2, k3, c_in, c_out) to (k1, k2, k3, c_out, c_in)
                if val_native.shape == state_dict[key].shape:
                    val = val_native.contiguous()
                else:
                    assert val.shape.__len__() == 5, 'the model is trained on spconv1.x, please re-train the model on spconv2.x'
                    val_implicit = val.permute(4, 0, 1, 2, 3)  # (k1, k2, k3, c_in, c_out) to (c_out, k1, k2, k3, c_in)
                    if val_implicit.shape == state_dict[key].shape:
                        val = val_implicit.contiguous()

            if key in state_dict and state_dict[key].shape == val.shape:
                update_model_state[key] = val
                # logger.info('Update weight %s: %s' % (key, str(val.shape)))

        if strict:
            self.load_state_dict(update_model_state)
        else:
            state_dict.update(update_model_state)
            self.load_state_dict(state_dict)
        return state_dict, update_model_state

    def load_params_from_file(self, filename, logger, to_cpu=False):
        if not os.path.isfile(filename):
            raise FileNotFoundError

        logger.info('==> Loading parameters from checkpoint %s to %s' % (filename, 'CPU' if to_cpu else 'GPU'))
        loc_type = torch.device('cpu') if to_cpu else None
        checkpoint = torch.load(filename, map_location=loc_type)
        model_state_disk = checkpoint['model_state']

        version = checkpoint.get("version", None)
        if version is not None:
            logger.info('==> Checkpoint trained from version: %s' % version)

        state_dict, update_model_state = self._load_state_dict(model_state_disk, strict=False)

        for key in state_dict:
            if key not in update_model_state:
                logger.info('Not updated weight %s: %s' % (key, str(state_dict[key].shape)))

        logger.info('==> Done (loaded %d/%d)' % (len(update_model_state), len(state_dict)))

    def load_params_with_optimizer(self, filename, to_cpu=False, optimizer=None, logger=None):
        if not os.path.isfile(filename):
            raise FileNotFoundError

        logger.info('==> Loading parameters from checkpoint %s to %s' % (filename, 'CPU' if to_cpu else 'GPU'))
        loc_type = torch.device('cpu') if to_cpu else None
        checkpoint = torch.load(filename, map_location=loc_type)
        epoch = checkpoint.get('epoch', -1)
        it = checkpoint.get('it', 0.0)

        self._load_state_dict(checkpoint['model_state'], strict=True)

        if optimizer is not None:
            if 'optimizer_state' in checkpoint and checkpoint['optimizer_state'] is not None:
                logger.info('==> Loading optimizer parameters from checkpoint %s to %s'
                            % (filename, 'CPU' if to_cpu else 'GPU'))
                optimizer.load_state_dict(checkpoint['optimizer_state'])
            else:
                assert filename[-4] == '.', filename
                src_file, ext = filename[:-4], filename[-3:]
                optimizer_filename = '%s_optim.%s' % (src_file, ext)
                if os.path.exists(optimizer_filename):
                    optimizer_ckpt = torch.load(optimizer_filename, map_location=loc_type)
                    optimizer.load_state_dict(optimizer_ckpt['optimizer_state'])

        if 'version' in checkpoint:
            print('==> Checkpoint trained from version: %s' % checkpoint['version'])
        logger.info('==> Done')

        return it, epoch

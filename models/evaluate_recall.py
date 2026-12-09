import numpy as np
import torch
from functools import reduce
from util.misc import intersect_2d, argsort_desc
from util.box_ops import box_iou, box_cxcywh_to_xyxy


class BasicSceneGraphEvaluator:
    def __init__(self, constraint, iou_threshold=0.5, nms_filter=False):
        self.result_dict = {}
        self.mode = 'sgdet'
        self.num_rel = 26
        self.num_attn = 3
        self.num_spatial = 6
        self.num_contact = 17

        self.result_dict[self.mode + '_recall'] = {10: [], 20: [], 50: [], 100: []}
        self.result_dict[self.mode + '_mean_recall_collect'] = {
            10: [[] for i in range(self.num_rel)],
            20: [[] for i in range(self.num_rel)],
            50: [[] for i in range(self.num_rel)],
            100: [[] for i in range(self.num_rel)],
            }

        self.constraint = constraint
        self.iou_threshold = iou_threshold
        self.nms_filter = nms_filter

    def print_stats(self):
        stats_dict = {}
        print('======================' + self.mode + '============================')

        for k, v in self.result_dict[self.mode + '_recall'].items():
            recall_val = np.mean(v) if len(v) > 0 else 0.0
            print(f'R@{k}: {recall_val:.6f}')
            stats_dict[f'R@{k}'] = recall_val

        for k, v in self.result_dict[self.mode + '_mean_recall_collect'].items():
            sum_recall = 0.0
            class_recall = []
            for idx in range(self.num_rel):
                if len(v[idx]) == 0:
                    tmp_recall = 0.0
                else:
                    tmp_recall = np.mean(v[idx])
                class_recall.append(tmp_recall)
                sum_recall += tmp_recall

            mean_recall_val = sum_recall / float(self.num_rel)

            print('Class Mean R@{}: '.format(k), class_recall)
            print('Overall Mean R@%i: %f' % (k, sum_recall / float(self.num_rel)))

            stats_dict[f'mR@{k}'] = mean_recall_val

        return stats_dict

    def evaluate_scene_graph(self, gt, pred):
        for idx, frame_gt in enumerate(gt):
            gt_boxes_tensor = frame_gt['boxes'].cpu() if torch.is_tensor(frame_gt['boxes']) else torch.tensor(frame_gt['boxes'])
            gt_classes = frame_gt['labels'].cpu().numpy() if torch.is_tensor(frame_gt['labels']) else np.array(frame_gt['labels'])

            attn_labels = frame_gt['attn_labels'].cpu()
            spatial_labels = frame_gt['spatial_labels'].cpu()
            contacting_labels = frame_gt['contacting_labels'].cpu()

            gt_relations = []
            human_idx = 0
            for obj_idx in range(len(frame_gt['obj_labels'])):
                attn_idx = int(torch.where(attn_labels[obj_idx])[0].item())
                gt_relations.append([human_idx, obj_idx + 1, attn_idx])

                spatial_idxes = torch.where(spatial_labels[obj_idx])[0]
                for spatial in spatial_idxes:
                    gt_relations.append([obj_idx + 1, human_idx, self.num_attn + int(spatial.item())])

                contact_idxes = torch.where(contacting_labels[obj_idx])[0]
                for contact in contact_idxes:
                    gt_relations.append([human_idx, obj_idx + 1, self.num_attn + self.num_spatial + int(contact.item())])

            gt_entry = {
                'gt_classes': gt_classes,
                'gt_relations': np.array(gt_relations, dtype=int),
                'gt_boxes': box_cxcywh_to_xyxy(gt_boxes_tensor).numpy(),
            }

            rels_i = np.concatenate((pred[idx]['pair_idx'],
                                     pred[idx]['pair_idx'][:,::-1],
                                     pred[idx]['pair_idx']), axis=0)
            
            pred_scores_1 = np.concatenate((pred[idx]['attention_distribution'],
                                            np.zeros([pred[idx]['pair_idx'].shape[0], pred[idx]['spatial_distribution'].shape[1]]),
                                            np.zeros([pred[idx]['pair_idx'].shape[0], pred[idx]['contacting_distribution'].shape[1]])), axis=1)
            pred_scores_2 = np.concatenate((np.zeros([pred[idx]['pair_idx'].shape[0], pred[idx]['attention_distribution'].shape[1]]),
                                            pred[idx]['spatial_distribution'],
                                            np.zeros([pred[idx]['pair_idx'].shape[0], pred[idx]['contacting_distribution'].shape[1]])), axis=1)
            pred_scores_3 = np.concatenate((np.zeros([pred[idx]['pair_idx'].shape[0], pred[idx]['attention_distribution'].shape[1]]),
                                            np.zeros([pred[idx]['pair_idx'].shape[0], pred[idx]['spatial_distribution'].shape[1]]),
                                            pred[idx]['contacting_distribution']), axis=1)
            
            pred_entry = {
                'pred_boxes': box_cxcywh_to_xyxy(torch.tensor(pred[idx]['pred_boxes'])).numpy(),
                'pred_classes': pred[idx]['pred_labels'],
                'pred_rel_inds': rels_i,
                'obj_scores': pred[idx]['pred_scores'],
                'rel_scores': np.concatenate((pred_scores_1, pred_scores_2, pred_scores_3), axis=0)
            }

            self.evaluate_from_dict(gt_entry, pred_entry, self.mode, iou_thresh=self.iou_threshold, method=self.constraint,
                                    num_rel=self.num_rel, nms_filter=self.nms_filter)

    def evaluate_from_dict(self, gt_entry, pred_entry, mode, method=None, num_rel=26, **kwargs):
        gt_rels = gt_entry['gt_relations']
        gt_boxes = gt_entry['gt_boxes'].astype(float)
        gt_classes = gt_entry['gt_classes']

        pred_rel_inds = pred_entry['pred_rel_inds']
        rel_scores = pred_entry['rel_scores']
        pred_boxes = pred_entry['pred_boxes'].astype(float)
        pred_classes = pred_entry['pred_classes']
        obj_scores = pred_entry['obj_scores']

        if method == 'no':
            obj_scores_per_rel = obj_scores[pred_rel_inds].prod(1)
            overall_scores = obj_scores_per_rel[:, None] * (rel_scores)
            score_inds = argsort_desc(overall_scores)
            if kwargs['nms_filter']:
                score_inds = score_inds[:1000]
            else:
                score_inds = score_inds[:100]
            pred_rels = np.column_stack((pred_rel_inds[score_inds[:, 0]], score_inds[:, 1]))
            predicate_scores = rel_scores[score_inds[:, 0], score_inds[:, 1]]
        else:
            pred_rels = np.column_stack((pred_rel_inds, rel_scores.argmax(1)))
            predicate_scores = rel_scores.max(1)

        pred_to_gt = self.evaluate_recall(
                    gt_rels, gt_boxes, gt_classes,
                    pred_rels, pred_boxes, pred_classes,
                    predicate_scores, obj_scores, **kwargs)

        for k in self.result_dict[mode + '_recall']:
            match = reduce(np.union1d, pred_to_gt[:k])

            recall_hit = [0] * num_rel
            recall_count = [0] * num_rel

            for idx in range(len(match)):
                local_label = gt_rels[int(match[idx]), 2]
                recall_hit[int(local_label)] += 1

            for idx in range(gt_rels.shape[0]):
                local_label = gt_rels[idx, 2]
                recall_count[int(local_label)] += 1

            for n in range(num_rel):
                if recall_count[n] > 0:
                    self.result_dict[mode + '_mean_recall_collect'][k][n].append(float(recall_hit[n] / recall_count[n]))

            rec_i = float(len(match)) / float(gt_rels.shape[0])
            self.result_dict[mode + '_recall'][k].append(rec_i)

        return pred_to_gt

    def evaluate_recall(self, gt_rels, gt_boxes, gt_classes,
                        pred_rels, pred_boxes, pred_classes, rel_scores=None, cls_scores=None,
                        iou_thresh=0.5, nms_filter=False):
        if pred_rels.size == 0:
            return [[]]

        num_gt_relations = gt_rels.shape[0]
        assert num_gt_relations != 0
        gt_triplets, gt_triplet_boxes, _ = _triplet(gt_rels[:, 2],
                                                    gt_rels[:, :2],
                                                    gt_classes,
                                                    gt_boxes)

        pred_triplets, pred_triplet_boxes, relation_scores = _triplet(
            pred_rels[:, 2], pred_rels[:, :2], pred_classes, pred_boxes,
            rel_scores, cls_scores)

        sorted_scores = relation_scores.prod(1)
        pred_triplets = pred_triplets[sorted_scores.argsort()[::-1], :]
        pred_triplet_boxes = pred_triplet_boxes[sorted_scores.argsort()[::-1], :]
        relation_scores = relation_scores[sorted_scores.argsort()[::-1], :]
        scores_overall = relation_scores.prod(1)

        if not np.all(scores_overall[1:] <= scores_overall[:-1] + 1e-5):
            print("Somehow the relations weren't sorted properly: \n{}".format(scores_overall))

        if nms_filter:
            pred_triplets, pred_triplet_boxes, _ = triplet_nms_filter(pred_triplets, pred_triplet_boxes, scores_overall)

        pred_to_gt = self._compute_pred_matches(
            gt_triplets,
            pred_triplets,
            gt_triplet_boxes,
            pred_triplet_boxes,
            iou_thresh,
        )

        return pred_to_gt

    def _compute_pred_matches(self, gt_triplets, pred_triplets, gt_boxes, pred_boxes, iou_thresh):
        keeps = intersect_2d(gt_triplets, pred_triplets)

        gt_has_match = keeps.any(1)
        pred_to_gt = [[] for x in range(pred_boxes.shape[0])]

        for gt_ind, gt_box, keep_inds in zip(np.where(gt_has_match)[0],
                                             gt_boxes[gt_has_match],
                                             keeps[gt_has_match]):
            boxes = pred_boxes[keep_inds]

            sub_iou = box_iou(torch.tensor(gt_box[None, :4]), torch.tensor(boxes[:, :4]))[0]
            obj_iou = box_iou(torch.tensor(gt_box[None, 4:]), torch.tensor(boxes[:, 4:]))[0]
            inds = (sub_iou >= iou_thresh) & (obj_iou >= iou_thresh)

            inds = np.array(inds)[0]

            for i in np.where(keep_inds)[0][inds]:
                pred_to_gt[i].append(int(gt_ind))

        return pred_to_gt


def triplet_nms_filter(pred_triplets, pred_triplet_boxes, scores_overall):
    all_triplets = {}
    for pred_idx in range(len(pred_triplets)):
        triplet = str(pred_triplets[pred_idx])
        if triplet not in all_triplets:
            all_triplets[triplet] = {'triplet_boxes': [], 'scores': [], 'indexes': []}
        all_triplets[triplet]['triplet_boxes'].append(pred_triplet_boxes[pred_idx])
        all_triplets[triplet]['scores'].append(scores_overall[pred_idx])
        all_triplets[triplet]['indexes'].append(pred_idx)

    all_keep_inds = []
    for triplet, values in all_triplets.items():
        triplet_boxes, scores = values['triplet_boxes'], values['scores']
        keep_inds = pairwise_nms(np.array(triplet_boxes), np.array(scores))
        keep_inds = list(np.array(values['indexes'])[keep_inds])
        all_keep_inds.extend(keep_inds)
    all_keep_inds.sort()
    
    return pred_triplets[all_keep_inds], pred_triplet_boxes[all_keep_inds], all_keep_inds


def pairwise_nms(triplet_boxes, scores):
    nms_alpha, nms_beta, thres_nms = 1.0, 1.0, 0.9
    
    subs = triplet_boxes[:, :4]
    objs = triplet_boxes[:, 4:]

    sx1, sy1, sx2, sy2 = subs[:, 0], subs[:, 1], subs[:, 2], subs[:, 3]
    ox1, oy1, ox2, oy2 = objs[:, 0], objs[:, 1], objs[:, 2], objs[:, 3]

    sub_areas = (sx2 - sx1 + 1) * (sy2 - sy1 + 1)
    obj_areas = (ox2 - ox1 + 1) * (oy2 - oy1 + 1)

    order = scores.argsort()[::-1]

    keep_inds = []
    while order.size > 0:
        i = order[0]
        keep_inds.append(i)

        sxx1 = np.maximum(sx1[i], sx1[order[1:]])
        syy1 = np.maximum(sy1[i], sy1[order[1:]])
        sxx2 = np.minimum(sx2[i], sx2[order[1:]])
        syy2 = np.minimum(sy2[i], sy2[order[1:]])

        sw = np.maximum(0.0, sxx2 - sxx1 + 1)
        sh = np.maximum(0.0, syy2 - syy1 + 1)
        sub_inter = sw * sh
        sub_union = sub_areas[i] + sub_areas[order[1:]] - sub_inter

        oxx1 = np.maximum(ox1[i], ox1[order[1:]])
        oyy1 = np.maximum(oy1[i], oy1[order[1:]])
        oxx2 = np.minimum(ox2[i], ox2[order[1:]])
        oyy2 = np.minimum(oy2[i], oy2[order[1:]])

        ow = np.maximum(0.0, oxx2 - oxx1 + 1)
        oh = np.maximum(0.0, oyy2 - oyy1 + 1)
        obj_inter = ow * oh
        obj_union = obj_areas[i] + obj_areas[order[1:]] - obj_inter

        ovr = np.power(sub_inter/sub_union, nms_alpha) * np.power(obj_inter / obj_union, nms_beta)
        inds = np.where(ovr <= thres_nms)[0]

        order = order[inds + 1]
    return keep_inds


def _triplet(predicates, relations, classes, boxes,
             predicate_scores=None, class_scores=None):
    assert (predicates.shape[0] == relations.shape[0])
    sub_ob_classes = classes[relations[:, :2]]
    triplets = np.column_stack((sub_ob_classes[:, 0], predicates, sub_ob_classes[:, 1]))
    triplet_boxes = np.column_stack((boxes[relations[:, 0]], boxes[relations[:, 1]]))

    triplet_scores = None
    if predicate_scores is not None and class_scores is not None:
        triplet_scores = np.column_stack((
            class_scores[relations[:, 0]],
            class_scores[relations[:, 1]],
            predicate_scores,
        ))

    return triplets, triplet_boxes, triplet_scores


from pathlib import Path

import torch

from .torchvision_datasets import CocoDetection as TvCocoDetection
from util.misc import get_local_rank, get_local_size
import datasets.transforms_single_prev as T
from .coco_video_parser import CocoVID

class DSGGDataset(TvCocoDetection):
    def __init__(self, img_folder, ann_file, transforms, local_rank=0, local_size=1, is_train=False):
        super(DSGGDataset, self).__init__(img_folder, ann_file,
                                          cache_mode=False, local_rank=local_rank, local_size=local_size)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(transforms)
        self.is_train = is_train
        self.ann_file = ann_file
        self.cocovid = CocoVID(self.ann_file)

    def __getitem__(self, idx):
        coco = self.coco
        img_id = self.ids[idx]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        target = coco.loadAnns(ann_ids)
        img_info = coco.loadImgs(img_id)[0]
        video_id = img_info['video_id']
        img_ids = self.cocovid.get_img_ids_from_vid(video_id)

        if (img_id-1) in img_ids:
            prev_img_id = img_id-1
        else:
            prev_img_id = img_id

        prev_ann_ids = coco.getAnnIds(imgIds=prev_img_id)
        prev_target = coco.loadAnns(prev_ann_ids)

        path_t = img_info['file_name']
        img_t = self.get_image(path_t)
        prev_img_info = coco.loadImgs(prev_img_id)[0]
        path_prev = prev_img_info['file_name']
        img_prev = self.get_image(path_prev)

        image_id = img_id
        image_id_prev = prev_img_id
        target      = {'image_id': image_id, 'annotations': target}
        target_prev = {'image_id': image_id_prev, 'annotations': prev_target}

        img, target, target_prev = self.prepare([img_t, img_prev], target, target_prev)

        if not self.is_train:
            target['img_path'] = path_t
            target_prev['img_path'] = path_prev

        return img, [target, target_prev]


class ConvertCocoPolysToMask(object):
    def __init__(self, transforms):
        self._transforms = transforms

    def _convert_one(self, pil_img, raw_target):
        w, h = pil_img.size

        image_id = torch.tensor([raw_target["image_id"]], dtype=torch.int64)

        anno = raw_target["annotations"]
        anno = [obj for obj in anno if ('iscrowd' not in obj) or obj['iscrowd'] in (0, -1)]

        boxes = [obj["bbox"] for obj in anno]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        attn_labels, spatial_labels, contacting_labels = [], [], []
        for oid in range(1, len(anno)):
            obj = anno[oid]
            attn_obj_label = torch.zeros(3)
            spatial_obj_label = torch.zeros(6)
            contacting_obj_label = torch.zeros(17)

            attn_obj_label[obj['attention_rel']] = 1
            spatial_obj_label[torch.tensor(obj['spatial_rel']) - 3] = 1
            contacting_obj_label[torch.tensor(obj['contact_rel']) - 9] = 1

            attn_labels.append(attn_obj_label)
            spatial_labels.append(spatial_obj_label)
            contacting_labels.append(contacting_obj_label)

        if len(attn_labels) > 0:
            attn_labels = torch.stack(attn_labels, dim=0)
            spatial_labels = torch.stack(spatial_labels, dim=0)
            contacting_labels = torch.stack(contacting_labels, dim=0)
        else:
            attn_labels = torch.zeros(0, 3)
            spatial_labels = torch.zeros(0, 6)
            contacting_labels = torch.zeros(0, 17)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno], dtype=torch.int64)[keep]
        area = torch.tensor([obj["area"] for obj in anno], dtype=torch.float32)[keep]

        if keep.numel() > 0:
            attn_labels = attn_labels[keep[1:]] if attn_labels.numel() > 0 else attn_labels
            spatial_labels = spatial_labels[keep[1:]] if spatial_labels.numel() > 0 else spatial_labels
            contacting_labels = contacting_labels[keep[1:]] if contacting_labels.numel() > 0 else contacting_labels

        target = {}
        target["image_id"] = image_id
        target["orig_size"] = torch.as_tensor([int(h), int(w)], dtype=torch.int64)
        target["size"] = torch.as_tensor([int(h), int(w)], dtype=torch.int64)
        target["boxes"] = boxes
        target["labels"] = classes
        target["iscrowd"] = iscrowd
        target["area"] = area

        rel = {
            "attn_labels": attn_labels,
            "spatial_labels": spatial_labels,
            "contacting_labels": contacting_labels,
        }
        return target, rel

    def _finalize_rel_fields(self, target, rel):
        boxes = target["boxes"]
        labels = target["labels"]

        num_objs = labels.shape[0] - 1
        if num_objs <= 0 or (labels == 1).sum() == 0:
            target['obj_labels'] = torch.zeros((0,), dtype=torch.int64)
            target['sub_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
            target['obj_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
            target['attn_labels'] = torch.zeros((0, 3), dtype=torch.float32)
            target['spatial_labels'] = torch.zeros((0, 6), dtype=torch.float32)
            target['contacting_labels'] = torch.zeros((0, 17), dtype=torch.float32)
            return target

        target['obj_labels'] = labels[1:]
        target['sub_boxes'] = boxes[0].repeat((num_objs, 1))
        target['obj_boxes'] = boxes[1:]

        target['attn_labels'] = rel["attn_labels"].to(torch.float32)
        target['spatial_labels'] = rel["spatial_labels"].to(torch.float32)
        target['contacting_labels'] = rel["contacting_labels"].to(torch.float32)
        return target

    def __call__(self, images, target, target_prev):
        assert isinstance(images, list) and len(images) == 2

        target_t, rel_t = self._convert_one(images[0], target)
        target_p, rel_p = self._convert_one(images[1], target_prev)

        images, target_t, target_p = self._transforms(images, target_t, target_p)

        if isinstance(images, list):
            image = torch.cat(images, dim=0)
        else:
            image = images

        target_t = self._finalize_rel_fields(target_t, rel_t)
        target_p = self._finalize_rel_fields(target_p, rel_p)

        return image, target_t, target_p


def make_coco_transforms(image_set):
    normalize = T.Compose_targets([
        T.ToTensor_targets(),
        T.Normalize_targets([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    FIXED = 518
    if image_set == 'train':
        return T.Compose_targets([
            T.RandomHorizontalFlip_targets(),
            T.ResizeFixed_targets((FIXED, FIXED)),
            normalize,
        ])


    raise ValueError(f'unknown {image_set}')


def build(image_set, args):
    root = Path(args.ag_path)
    assert root.exists(), f'provided Action Genome path {root} does not exist'
    PATHS = {
        "train": (root, root / "annotations" / 'ag_train_coco_style.json'),
        "val": (root, root / "annotations" / 'ag_test_coco_style.json'),
    }
    img_folder, anno_file = PATHS[image_set]
    dataset = DSGGDataset(img_folder, anno_file, transforms=make_coco_transforms(image_set), local_rank=get_local_rank(), local_size=get_local_size(), is_train=(not args.eval))
    return dataset

import torchvision.transforms.functional as F
from pathlib import Path

import torch

from .torchvision_datasets import CocoDetection as TvCocoDetection
from util.misc import get_local_rank, get_local_size
import datasets.transforms_multi as T

from .coco_video_parser import CocoVID


def reference_offsets(num_ref_frames):
    if num_ref_frames not in (2, 4, 6, 8):
        raise ValueError(f'num_ref_frames must be one of 2, 4, 6, 8, got {num_ref_frames}')
    half = num_ref_frames // 2
    reach = max(half, 2)
    return list(range(-reach, -reach + half)) + list(range(reach - half + 1, reach + 1))


class DSGGDataset(TvCocoDetection):
    def __init__(self, img_folder, ann_file, transforms, num_ref_frames=4, is_train=True, local_rank=0, local_size=1):
        super(DSGGDataset, self).__init__(img_folder, ann_file,
                                          cache_mode=False, local_rank=local_rank, local_size=local_size)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(transforms)
        self.is_train = is_train

        self.ann_file = ann_file
        self.num_ref_frames = num_ref_frames
        self.cocovid = CocoVID(self.ann_file)

    def __getitem__(self, idx):
        imgs = []
        coco = self.coco
        img_id = self.ids[idx]

        ann_ids = coco.getAnnIds(imgIds=img_id)
        target = coco.loadAnns(ann_ids)
        img_info = coco.loadImgs(img_id)[0]
        path = img_info['file_name']
        video_id = img_info['video_id']

        img = self.get_image(path)
        target = {'image_id': img_id, 'annotations': target}

        img, target = self.prepare(img, target)
        if not self.is_train:
            target['img_path'] = path
        imgs.append(img)

        video_all_img_ids = self.cocovid.get_img_ids_from_vid(video_id)
        ref_img_ids = []

        try:
            curr_idx = video_all_img_ids.index(img_id)
        except ValueError:
            curr_idx = 0

        last_idx = len(video_all_img_ids) - 1

        for off in reference_offsets(self.num_ref_frames):
            target_idx = curr_idx + off
            target_idx = max(0, min(target_idx, last_idx))
            ref_id = video_all_img_ids[target_idx]
            ref_img_ids.append(ref_id)

        for ref_id in ref_img_ids:
            ref_info = coco.loadImgs(ref_id)[0]
            ref_img = self.get_image(ref_info['file_name'])
            imgs.append(ref_img)

        if self._transforms is not None:
            imgs, target = self._transforms(imgs, target)

        target = self.post_process_target(target)

        return torch.cat(imgs, dim=0), target

    def post_process_target(self, target):
        classes = target['labels']
        num_objs = len(classes) - 1

        if num_objs <= 0 or (classes == 1).sum() == 0:
            target['obj_labels'] = torch.zeros((0,), dtype=torch.int64)
            target['sub_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
            target['obj_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
        else:
            target['obj_labels'] = target['labels'][1:]
            target['sub_boxes'] = target['boxes'][0].repeat((num_objs, 1))
            target['obj_boxes'] = target['boxes'][1:]
        return target

class ConvertCocoPolysToMask(object):
    def __init__(self, transforms):
        self._transforms = transforms

    def __call__(self, image, target):
        w, h = image.size
        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno = target["annotations"]
        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0 or obj['iscrowd'] == -1]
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
        attn_labels = torch.stack(attn_labels, dim=0)
        spatial_labels = torch.stack(spatial_labels, dim=0)
        contacting_labels = torch.stack(contacting_labels, dim=0)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])[keep]
        area = torch.tensor([obj["area"] for obj in anno])[keep]
        attn_labels = attn_labels[keep[1:]]
        spatial_labels = spatial_labels[keep[1:]]
        contacting_labels = contacting_labels[keep[1:]]

        target = {}
        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])
        target['boxes'] = boxes
        target['labels'] = classes
        target["iscrowd"] = iscrowd
        target["area"] = area

        num_objs = len(classes) - 1
        if num_objs == 0 or (classes == 1).sum() == 0:
            target['attn_labels'] = torch.zeros((0, 3), dtype=torch.float32)
            target['spatial_labels'] = torch.zeros((0, 6), dtype=torch.float32)
            target['contacting_labels'] = torch.zeros((0, 17), dtype=torch.float32)
        else:
            target['attn_labels'] = attn_labels
            target['spatial_labels'] = spatial_labels
            target['contacting_labels'] = contacting_labels

        return image, target


class ResizeFixed(object):
    def __init__(self, size_hw):
        self.size_hw = size_hw

    def __call__(self, image, target):
        h, w = self.size_hw
        image = [F.resize(img, [h, w]) for img in image]
        self._scale_boxes(target, h, w)
        return image, target

    def _scale_boxes(self, t_dict, h, w):
        if "boxes" in t_dict:
            oh, ow = t_dict["size"].tolist() if "size" in t_dict else t_dict["orig_size"].tolist()
            scale_y = h / float(oh)
            scale_x = w / float(ow)
            boxes = t_dict["boxes"]
            boxes = boxes * torch.tensor([scale_x, scale_y, scale_x, scale_y], dtype=boxes.dtype)
            t_dict["boxes"] = boxes
        t_dict["size"] = torch.as_tensor([int(h), int(w)])


def make_coco_transforms(image_set):
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    FIXED = 518
    if image_set in ('train', 'val'):
        return T.Compose([
            ResizeFixed((FIXED, FIXED)),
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
    dataset = DSGGDataset(img_folder, anno_file, transforms=make_coco_transforms(image_set), is_train=(not args.eval),
                          num_ref_frames=args.num_ref_frames, local_rank=get_local_rank(), local_size=get_local_size())

    return dataset

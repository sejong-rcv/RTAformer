from .ag_single import build as build_ag_single
from .ag_single_prev import build as build_ag_single_prev
from .ag_multi import build as build_ag_multi


def build_dataset(image_set, args):
    if args.stage == 'spatial':
        if image_set == 'train':
            return build_ag_single_prev(image_set, args)
        return build_ag_single(image_set, args)
    if args.stage == 'temporal':
        return build_ag_multi(image_set, args)
    raise ValueError(f'unknown stage {args.stage}')

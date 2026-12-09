from .dsgg_single_sgdet import build as build_spatial
from .dsgg_multi_sgdet import build as build_temporal


def build_model(args):
    if args.stage == 'spatial':
        return build_spatial(args)
    if args.stage == 'temporal':
        return build_temporal(args)
    raise ValueError(f'unknown stage {args.stage}')

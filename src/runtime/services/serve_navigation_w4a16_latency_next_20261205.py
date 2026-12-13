"""W4A16 service with independently switchable exact frontend and visual cache paths."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import serve_navigation_w4a16_latency_20261205 as base
from navigation_stage2_common import ROOT, digest, write


VARIANTS = ('cache_fast', 'cache_wide_fast', 'visual_miss', 'visual_miss_fast', 'visual_miss_wide_fast')
VISUAL_FILES = ('navigation_vision_selective_gpu64_20261204.py',
                'navigation_vision_tiered_lru_20261204.py', 'navigation_vision_tiered_helper_20261204.py',
                'navigation_w4a16_visual_miss_20261205.py')


def source_hashes(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    names = [Path(__file__).name]
    if variant.startswith('visual_miss'):
        names.extend(VISUAL_FILES)
    if variant.endswith('fast'):
        names.append('navigation_w4a16_fast_pixels_20261205.py')
    return {**base.source_hashes('cache'), **{n:digest(ROOT/'checks'/n) for n in names}}


def extra_source_hashes(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant.endswith('fast'):
        import navigation_w4a16_fast_pixels_20261205 as fast
        return fast.contract()['files']
    return {}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=base.NATIVE_SESSIONS,required=True)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    assert run.is_relative_to(ROOT/'logs') and run.is_dir() and not (run/'launch.json').exists()
    assert 1024<=args.port<65536
    reference,table=base.baseline_binding(args.group)
    sources=source_hashes(args.variant)
    extras=extra_source_hashes(args.variant)
    for key in list(os.environ):
        if key.startswith('PROJECT2_'):
            del os.environ[key]
    os.environ.update(reference['candidate_environment'],PROJECT2_W4A16_REPAIR_TABLE=str(table))
    import serve_navigation_latency_20261120 as native
    import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
    if '_wide_' in args.variant:
        jpeg.CAPACITY=200
        jpeg.CPU_PIXEL_BYTES=1450*2**20
    if args.variant.startswith('visual_miss'):
        import navigation_w4a16_visual_miss_20261205 as visual
    else:
        import navigation_vision_cache_selective_next_20261204 as visual
    if args.variant.endswith('fast'):
        import navigation_w4a16_fast_pixels_20261205 as fast

    def prepare(path,launch):
        assert Path(path)==run/'launch.json'
        for k in ('group','recipe','versions','model_name','model_weights_sha256','model_config_sha256',
                  'engine','sources_sha256','candidate_environment'):
            assert launch[k]==reference[k],k
        launch.update(variant=args.variant,baseline_launch_source=(
            base.NATIVE_RUN/base.NATIVE_SESSIONS[args.group]/'service/launch.json').relative_to(ROOT).as_posix(),
            baseline_frozen_table_source=table.relative_to(ROOT).as_posix(),baseline_frozen_table_sha256=digest(table),
            sources_sha256=sources,extra_sources_sha256=extras,vision_cache_contract=visual.contract('cpu'),
            jpeg_preprocess_contract=jpeg.contract())
        if args.variant.startswith('visual_miss'):
            launch['visual_miss_contract']=visual.miss_contract()
        if args.variant.endswith('fast'):
            launch['fast_pixel_contract']=fast.contract()
        base.snapshot(run,sources)
        for name,expected in extras.items():
            copy=run/'source_snapshot'/name
            copy.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,copy)
            assert digest(copy)==expected
        write(path,launch)
        assert visual.install('cpu')
        jpeg.install(run)
        if args.variant.endswith('fast'):
            fast.install(run)

    previous_write,argv=native.write,sys.argv
    try:
        native.write=prepare
        sys.argv=[argv[0],'--group',args.group,'--run-dir',str(run),'--port',str(args.port)]
        native.main()
    finally:
        native.write,sys.argv=previous_write,argv


if __name__=='__main__':
    main()

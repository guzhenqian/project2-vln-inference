"""Layer-selected cuBLASLt candidate on top of the frozen W4A16 service."""
import argparse
from pathlib import Path
import shutil
import sys

import serve_navigation_w4a16_latency_20261205 as base
import serve_navigation_w4a16_latency_next_20261205 as frontend
from audit_w4a16_cublaslt_20261205 import audit_lt
from navigation_stage2_common import ROOT, digest


VARIANTS=('lt','lt_cache_fast')
RUNTIME='navigation_w4a16_cublaslt_runtime_20261205.py'
KERNEL_SOURCES=(RUNTIME,'navigation_w4a16_latency_kernel_20261205.py',
                'w4a16_cublaslt_plan_20261205.cpp','w4a16_cublaslt_frozen_20261205.cpp',
                'audit_w4a16_cublaslt_20261205.py')


def upstream(variant):
    if variant=='lt':
        return base,'baseline'
    if variant=='lt_cache_fast':
        return frontend,'cache_fast'
    raise ValueError(variant)


def source_hashes(variant):
    module,arm=upstream(variant)
    return {**module.source_hashes(arm),Path(__file__).name:digest(Path(__file__)),
            **{name:digest(ROOT/'checks'/name) for name in KERNEL_SOURCES}}


def extra_source_hashes(variant):
    module,arm=upstream(variant)
    return module.extra_source_hashes(arm) if module is frontend else {}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=base.NATIVE_SESSIONS,required=True)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    module,underlying=upstream(args.variant)
    sources=source_hashes(args.variant)
    extra=extra_source_hashes(args.variant)
    previous,argv=module.write,sys.argv

    def prepare(path,launch):
        assert Path(path)==run/'launch.json' and launch['variant']==underlying
        assert launch['sources_sha256']==module.source_hashes(underlying)
        assert launch.get('extra_sources_sha256',{})==extra
        # The upstream validated and snapshotted all of its own original files.
        # Add only the dedicated entered launcher, language module and C++ sources.
        for name in (Path(__file__).name,*KERNEL_SOURCES):
            copy=run/'source_snapshot'/name
            if not copy.exists():
                shutil.copyfile(ROOT/'checks'/name,copy)
            assert digest(copy)==sources[name]
        launch.update(variant=args.variant,upstream_variant=underlying,sources_sha256=sources,
                      extra_sources_sha256=extra,cublaslt_runtime=RUNTIME,
                      cublaslt_evidence='w4a16_cublaslt_install.json and per-request w4a16_cublaslt_request_*.json')
        previous(path,launch)
        import navigation_w4a16_cublaslt_runtime_20261205 as runtime
        runtime.install()

    try:
        module.write=prepare
        sys.argv=[argv[0],'--group',args.group,'--run-dir',str(run),'--port',str(args.port),'--variant',underlying]
        module.main()
    finally:
        module.write,sys.argv=previous,argv


if __name__=='__main__':
    main()

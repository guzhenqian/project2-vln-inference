"""Run a dedicated single-token Marlin Decode with a selected frozen frontend."""
import argparse
from pathlib import Path
import shutil
import sys

import serve_navigation_w4a16_latency_20261205 as base
import serve_navigation_w4a16_latency_next_20261205 as frontend
from navigation_stage2_common import ROOT, digest


ARMS={
    'marlin': (base,'baseline'),
    'marlin_cache_fast': (frontend,'cache_fast'),
    'marlin_visual_miss_wide_fast': (frontend,'visual_miss_wide_fast'),
}
RUNTIME='navigation_w4a16_marlin_runtime_20261205.py'
KERNEL_SOURCES=(RUNTIME,'navigation_w4a16_marlin_20261205.py','audit_w4a16_marlin_20261205.py')
BINARY='tmp/w4a16_marlin_20261205/_C.abi3.so'


def source_hashes(variant):
    module,underlying=ARMS[variant]
    files=(Path(__file__).name,*KERNEL_SOURCES)
    return {**module.source_hashes(underlying),**{name:digest(ROOT/'checks'/name) for name in files}}


def extra_source_hashes(variant):
    from navigation_w4a16_marlin_20261205 import BINARY_SHA256
    module,underlying=ARMS[variant]
    extra=module.extra_source_hashes(underlying) if module is frontend else {}
    assert digest(ROOT/BINARY)==BINARY_SHA256
    return {**extra,BINARY:BINARY_SHA256}


def audit_marlin(directory,result):
    from audit_w4a16_marlin_20261205 import audit_marlin as verify
    return verify(directory,result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=base.NATIVE_SESSIONS,required=True)
    parser.add_argument('--variant',choices=ARMS,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    module,underlying=ARMS[args.variant]
    sources=source_hashes(args.variant)
    extra=extra_source_hashes(args.variant)
    previous,argv=module.write,sys.argv

    def prepare(path,launch):
        assert Path(path)==run/'launch.json' and launch['variant']==underlying
        assert launch['sources_sha256']==module.source_hashes(underlying)
        assert launch.get('extra_sources_sha256',{})=={k:v for k,v in extra.items() if k!=BINARY}
        snapshot=run/'source_snapshot'
        for name in (Path(__file__).name,*KERNEL_SOURCES):
            copy=snapshot/name
            shutil.copyfile(ROOT/'checks'/name,copy)
            assert digest(copy)==sources[name]
        binary_snapshot=snapshot/BINARY
        binary_snapshot.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/BINARY,binary_snapshot)
        assert digest(binary_snapshot)==extra[BINARY]
        launch.update(variant=args.variant,upstream_variant=underlying,sources_sha256=sources,
                      extra_sources_sha256=extra,marlin_runtime=RUNTIME,marlin_binary=BINARY,
                      marlin_evidence='w4a16_marlin_install.json and per-request w4a16_marlin_request_*.json')
        previous(path,launch)
        import navigation_w4a16_marlin_runtime_20261205 as runtime
        runtime.install()

    try:
        module.write=prepare
        sys.argv=[argv[0],'--group',args.group,'--run-dir',str(run),'--port',str(args.port),'--variant',underlying]
        module.main()
    finally:
        module.write,sys.argv=previous,argv


if __name__=='__main__':
    main()

"""W4A16 frontend with case-local, read-only shared host pixel buffers."""
import argparse
from pathlib import Path
import shutil
import sys

from navigation_stage2_common import ROOT, digest
import navigation_w4a16_host_shared_20261205 as shared
import serve_navigation_w4a16_latency_next_20261205 as frontend


VARIANTS = {'host_shared_64':'cache_fast', 'host_shared':'cache_wide_fast'}


def source_hashes(variant):
    return {**frontend.source_hashes(VARIANTS[variant]), Path(__file__).name:digest(__file__),
            Path(shared.__file__).name:digest(shared.__file__)}


def extra_source_hashes(variant):
    return frontend.extra_source_hashes(VARIANTS[variant])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('awq_w4a16', 'gptq_w4a16'), required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
    old_write, old_contract, old_install, argv = frontend.write, jpeg.contract, jpeg.install, sys.argv

    def jpeg_contract():
        return dict(old_contract(), tensors='private pixel storage shared through version-guarded views; independent metadata')

    def prepare(path, launch):
        assert launch['variant'] == VARIANTS[args.variant]
        assert launch['jpeg_preprocess_contract'] == jpeg_contract()
        sources=source_hashes(args.variant)
        for source in (Path(__file__), Path(shared.__file__)):
            dst = run/'source_snapshot'/source.name
            shutil.copyfile(source,dst)
            assert digest(dst) == sources[source.name]
        launch.update(upstream_variant=launch['variant'],variant=args.variant,host_shared_contract=shared.contract(),
                      sources_sha256=sources)
        old_write(path,launch)

    def install(directory):
        old_install(directory)
        shared.install(directory)

    try:
        frontend.write, jpeg.contract, jpeg.install = prepare, jpeg_contract, install
        sys.argv=[argv[0], '--group', args.group, '--run-dir', str(run), '--port', str(args.port),
                  '--variant', VARIANTS[args.variant]]
        frontend.main()
    finally:
        frontend.write, jpeg.contract, jpeg.install, sys.argv = old_write, old_contract, old_install, argv


if __name__ == '__main__':
    main()

"""Bind a language-route experiment to an established W4A16 navigation service."""
import argparse
import importlib
from pathlib import Path
import shutil
import sys

import serve_navigation_w4a16_latency_20261205 as base
import serve_navigation_w4a16_latency_next_20261205 as frontend
from navigation_stage2_common import ROOT,digest


class GateService:
    def __init__(self,entry,arms,runtime,dependencies,selection,launch_fields,binary=None):
        self.arms=arms
        self.runtime=runtime
        self.files=(Path(entry).name,Path(__file__).name,runtime,*dependencies)
        self.selection=selection
        self.binary=binary
        self.launch_fields=launch_fields

    def source_hashes(self,variant):
        module,arm=self.arms[variant]
        return {**module.source_hashes(arm),**{n:digest(ROOT/'checks'/n) for n in self.files}}

    def local_artifacts(self):
        files={self.selection:digest(ROOT/self.selection)}
        if self.binary:
            from navigation_w4a16_marlin_20261205 import BINARY_SHA256
            assert digest(ROOT/self.binary)==BINARY_SHA256
            files[self.binary]=BINARY_SHA256
        return files

    def extra_source_hashes(self,variant):
        module,arm=self.arms[variant]
        upstream=module.extra_source_hashes(arm) if module is frontend else {}
        return {**upstream,**self.local_artifacts()}

    def main(self):
        parser=argparse.ArgumentParser(description='Run a frozen W4A16 gate route on native navigation.')
        parser.add_argument('--group',choices=base.NATIVE_SESSIONS,required=True)
        parser.add_argument('--variant',choices=self.arms,required=True)
        parser.add_argument('--run-dir',type=Path,required=True)
        parser.add_argument('--port',type=int,required=True)
        args=parser.parse_args()
        run=args.run_dir.resolve()
        module,upstream=self.arms[args.variant]
        sources=self.source_hashes(args.variant)
        extras=self.extra_source_hashes(args.variant)
        previous,argv=module.write,sys.argv

        def prepare(path,launch):
            assert Path(path)==run/'launch.json' and launch['variant']==upstream
            assert launch['sources_sha256']==module.source_hashes(upstream)
            local=tuple(k for k in (self.binary,self.selection) if k)
            assert launch.get('extra_sources_sha256',{})=={k:v for k,v in extras.items() if k not in local}
            snapshot=run/'source_snapshot'
            for name in self.files:
                copy=snapshot/name
                shutil.copyfile(ROOT/'checks'/name,copy)
                assert digest(copy)==sources[name]
            for name in local:
                copy=snapshot/name
                copy.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/name,copy)
                assert digest(copy)==extras[name]
            launch.update(variant=args.variant,upstream_variant=upstream,sources_sha256=sources,
                          extra_sources_sha256=extras,**self.launch_fields)
            previous(path,launch)
            importlib.import_module(Path(self.runtime).stem).install()

        try:
            module.write=prepare
            sys.argv=[argv[0],'--group',args.group,'--run-dir',str(run),'--port',str(args.port),'--variant',upstream]
            module.main()
        finally:
            module.write,sys.argv=previous,argv

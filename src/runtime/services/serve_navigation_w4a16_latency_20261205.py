"""Serve the frozen W4A16 navigation baseline and its case-local latency variants."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import sys

from navigation_stage2_common import ROOT, digest, read, write


NATIVE_RUN = ROOT/'logs/navigation_latency_20261120/navigation_native2_v1'
NATIVE_SESSIONS = {'awq_w4a16': '01_awq_w4a16_inprocess2', 'gptq_w4a16': '00_gptq_w4a16_inprocess2'}
CACHE_PROTOCOL = ROOT/'logs/navigation_w4a8_next_20261204/silu_cpu_jpeg4_awq_v1/protocol.json'
CACHE_FILES = (
    'navigation_latency_vision_cpu_cache_v2_20261120.py',
    'navigation_latency_vision_qmax_20261120.py',
    'navigation_vision_cache_strict_padding_20261204.py',
    'navigation_vision_cache_strict_20261204.py',
    'navigation_vision_cache_selective_next_20261204.py',
    'navigation_w4a8_jpeg_preprocess_next_20261204.py',
)
KERNEL_FILE = 'navigation_w4a16_latency_kernel_20261205.py'
VARIANTS = ('baseline', 'cache', 'kernel', 'combined')


def baseline_binding(group):
    historical = NATIVE_RUN/NATIVE_SESSIONS[group]/'service'
    launch = read(historical/'launch.json')
    execution = read(historical/'repair_execution_audit.json')['frozen_launch_table']
    expected_table = execution['frozen_table_source']
    table = ROOT/'logs/navigation_repair_20261112/initial_sequence_v1/w4_screens'/group/'service/repair_execution_audit.json'
    assert execution['selection_mode'] == 'replayed_frozen_table'
    assert digest(table) == expected_table['sha256']
    assert execution['model_weights_sha256'] == launch['model_weights_sha256']
    for name, expected in launch['sources_sha256'].items():
        assert digest(ROOT/'checks'/name) == expected, 'Historical baseline source changed: '+name
    return launch, table


def cache_sources():
    historical = read(CACHE_PROTOCOL)['source_sha256']
    sources = {}
    for name in CACHE_FILES:
        sources[name] = digest(ROOT/'checks'/name)
        assert sources[name] == historical['checks/'+name], 'Frozen cache source changed: '+name
    return sources


def kernel_files():
    """Read optional static dependency lists without importing a GPU kernel."""
    names = {'SOURCE_FILES': (), 'SELECTION_FILES': ()}
    tree = ast.parse((ROOT/'checks'/KERNEL_FILE).read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                names[target.id] = ast.literal_eval(node.value)
    sources = [KERNEL_FILE, *names['SOURCE_FILES']]
    selections = names['SELECTION_FILES']
    assert all(Path(name).name == name and name.endswith('.py') for name in sources)
    assert all((ROOT/name).resolve().is_relative_to(ROOT) and name.endswith('.json') for name in selections)
    return sources, selections


def source_hashes(variant):
    """Materialize all execution-source digests without importing the GPU stack."""
    if variant not in VARIANTS:
        raise ValueError('Unknown W4A16 service variant: '+str(variant))
    native = read(NATIVE_RUN/NATIVE_SESSIONS['awq_w4a16']/'service/launch.json')['sources_sha256']
    sources = {**native, Path(__file__).name: digest(Path(__file__))}
    if variant in ('cache', 'combined'):
        sources.update(cache_sources())
    if variant in ('kernel', 'combined'):
        kernels, _ = kernel_files()
        sources.update({name: digest(ROOT/'checks'/name) for name in kernels})
    return sources


def snapshot(run, sources):
    destination = run/'source_snapshot'
    destination.mkdir()
    for name, expected in sources.items():
        shutil.copyfile(ROOT/'checks'/name, destination/name)
        assert digest(destination/name) == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=NATIVE_SESSIONS, required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    assert run.is_relative_to(ROOT/'logs') and run.is_dir()
    assert not (run/'launch.json').exists() and 1024 <= args.port < 65536
    reference, table = baseline_binding(args.group)
    cache = args.variant in ('cache', 'combined')
    kernel = args.variant in ('kernel', 'combined')
    sources = source_hashes(args.variant)
    assert all(sources[name] == sha for name, sha in reference['sources_sha256'].items())
    for k in list(os.environ):
        if k.startswith('PROJECT2_'):
            del os.environ[k]
    os.environ.update(reference['candidate_environment'])
    os.environ['PROJECT2_W4A16_REPAIR_TABLE'] = str(table)
    # Importing the archived launcher after binding the environment installs its
    # original UniExecutor/in-process bridge and native W4A16 module map.
    import serve_navigation_latency_20261120 as native

    def prepare(path, launch):
        assert Path(path) == run/'launch.json'
        for key in ('group', 'recipe', 'versions', 'model_name', 'model_weights_sha256',
                    'model_config_sha256', 'engine', 'sources_sha256', 'candidate_environment'):
            assert launch[key] == reference[key], 'Baseline contract mismatch: '+key
        if cache:
            import navigation_vision_cache_selective_next_20261204 as visual
            import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
            launch.update(vision_cache_contract=visual.contract('cpu'), jpeg_preprocess_contract=jpeg.contract())
        if kernel:
            import navigation_w4a16_latency_kernel_20261205 as language
            _, selections = kernel_files()
            launch['kernel_selection_sha256'] = {name: digest(ROOT/name) for name in selections}
        launch.update(variant=args.variant, baseline_launch_source=str(
            (NATIVE_RUN/NATIVE_SESSIONS[args.group]/'service/launch.json').relative_to(ROOT).as_posix()),
            baseline_frozen_table_source=table.relative_to(ROOT).as_posix(),
            baseline_frozen_table_sha256=digest(table))
        launch['sources_sha256'] = sources
        snapshot(run, sources)
        write(path, launch)
        if kernel:
            language.install()
        if cache:
            assert visual.install('cpu')
            jpeg.install(run)

    # The archived launcher constructs and verifies the exact engine, weights,
    # and recipe. Only the new run's receipt and optional local hooks are added.
    previous_write, previous_argv = native.write, sys.argv
    try:
        native.write = prepare
        sys.argv = [previous_argv[0], '--group', args.group, '--port', str(args.port), '--run-dir', str(run)]
        native.main()
    finally:
        native.write, sys.argv = previous_write, previous_argv


if __name__ == '__main__':
    main()

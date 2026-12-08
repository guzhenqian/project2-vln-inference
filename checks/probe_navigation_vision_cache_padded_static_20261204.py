"""CPU-only feature-gate and true epoch-reset checks; no torch import."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import navigation_vision_cache_padded_20261204 as cache
import serve_navigation_vision_cache_padded_20261204 as service


def main():
    checks = []
    from navigation_vision_cache_padding_20261204 import padding_plan, cache_eligible
    for missing,expected in enumerate((3,3,3,6,6,6,8,8,9),1):
        indices=list(reversed(range(missing)))
        padded=padding_plan(indices)
        assert len(padded)==expected and padded[:missing]==indices
        assert all(i in indices for i in padded)
    assert cache_eligible([[1,30,40]]*9)
    assert not cache_eligible([[1,30,40]]*8)
    assert not cache_eligible([[1,40,30]]*9)
    checks.append('padding3/6/8/9 preserves true miss order; dummy slots repeat only actual misses; non9/other grid bypass')
    root = Path(__file__).resolve().parents[1]
    for name in ('navigation_vision_cache_padded_20261204.py', 'serve_navigation_vision_cache_padded_20261204.py'):
        ast.parse((root/'checks'/name).read_text(encoding='utf-8'))
        checks.append('AST '+name)
    assert 'torch' not in sys.modules and 'lmdeploy' not in sys.modules
    checks.append('stdlib-only module/service imports, no GPU libraries')
    base = dict(metadata_equal=True, finite=True, distinct_storage=True,
                max_abs_error=.01, relative_l2=.001)
    accepted = dict(passed=False, features=[dict(base) for _ in range(4)])
    assert cache.approximate_pass(accepted) and accepted['passed'] is False
    for key,value in [('metadata_equal',False), ('finite',False), ('distinct_storage',False),
                      ('max_abs_error',.063), ('relative_l2',.0021), ('max_abs_error',float('nan'))]:
        bad = dict(passed=False, features=[dict(base) for _ in range(4)])
        bad['features'][0][key] = value
        assert not cache.approximate_pass(bad), key
    checks.append('tolerance gate rejects metadata/finite/error violations without rewriting strict verdict')
    with tempfile.TemporaryDirectory(prefix='project2_vision_static_') as tmp:
        p = Path(tmp)
        os.environ['PROJECT2_STAGE2_RUN_DIR'] = str(p)
        cache._MODE, cache._MODULE_SHA = 'cpu', 'CPU_STATIC_ONLY'
        (p/'launch.json').write_text(json.dumps(dict(vision_cache_contract=cache.contract('cpu'),
            model_weights_sha256='fixture_weight', model_config_sha256='fixture_config',
            engine=dict(dtype='float16'))))
        model = SimpleNamespace(visual=SimpleNamespace(training=False, spatial_merge_size=2,
            deepstack_visual_indexes=[8,16,24]), _fix_index=0,
            _fix_plan=[dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in range(2)])
        state = cache.State(model)
        for index,count in enumerate((2,9)):
            model._fix_index = index
            (p/f'input_{count}.json').write_text(json.dumps(dict(request_index=index)))
            state.begin([[1,30,40]]*count, count)
            state.numeric_passed.add(index)
        model._fix_index = 2
        try:
            state.begin([[1,30,40]]*2, 2)
        except RuntimeError as exc:
            assert 'epoch' in str(exc)
        else:
            raise AssertionError('Formal request accepted without epoch')
        (p/'vision_cache_epoch.json').write_text(json.dumps(dict(epoch='episodeA')))
        state.lru.entries['sentinel'], state.lru.bytes = ((),123), 123
        state.begin([[1,30,40]]*2, 2)
        assert state.lru.bytes == 0 and not state.lru.entries and state.generation == 2
        model._fix_index = 3
        state.lru.entries['sentinel'], state.lru.bytes = ((),123), 123
        state.begin([[1,30,40]]*9, 9)
        assert state.lru.bytes == 123 and state.generation == 2
        model._fix_index = 4
        (p/'vision_cache_epoch.json').write_text(json.dumps(dict(epoch='episodeB')))
        state.begin([[1,30,40]]*2, 2)
        assert state.lru.bytes == 0 and not state.lru.entries and state.generation == 3
        receipt = json.loads((p/'vision_cache_reset_0004.json').read_text())
        assert receipt['before']['bytes'] == 123 and receipt['after']['bytes'] == 0
    checks.append('warmup plan binding, missing formal epoch rejected, actual clear on new epoch only')
    for name,expected in [('navigation_latency_vision_cpu_cache_v2_20261120.py',cache.HELPER_SHA),
                          ('navigation_latency_vision_qmax_20261120.py',cache.COMPARATOR_SHA)]:
        assert hashlib.sha256((root/'checks'/name).read_bytes()).hexdigest() == expected
    assert cache.contract('cpu')['capacity'] == 200
    assert len(service.SOURCE_NAMES) == len(set(service.SOURCE_NAMES))
    assert all((root/'checks'/name).is_file() for name in service.SOURCE_NAMES)
    checks.append('frozen helper hashes, LRU200 and complete unique service source inventory')
    result = dict(passed=True, gpu_executed=False, torch_imported='torch' in sys.modules,
        checks=checks, contract=cache.contract('cpu'),
        sources_sha256={name:hashlib.sha256((root/'checks'/name).read_bytes()).hexdigest()
                        for name in service.SOURCE_NAMES})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

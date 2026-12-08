"""Select all 36 native compact SiLU outputs using the paired real-shape MLP measurements."""
from pathlib import Path

from navigation_stage2_common import ROOT, digest, read, write


def main():
    folder = ROOT / 'logs/navigation_w4a16_latency_20261205'
    parent_file = folder / 'combo23_gate_selection_v1.json'
    previous = read(parent_file)
    samples = {}
    for method, reference in previous['groups'].items():
        samples[method] = [
            {key: row[key] for key in ('layer', 'm', 'native_ms', 'native_compact_ms')}
            for row in reference['timings'] if row['inclusive_down']
        ]
        assert len(samples[method]) == 3
        assert all(row['native_compact_ms'] < row['native_ms'] for row in samples[method])
    assert set(samples) == {'awq', 'gptq'} and previous['qualified_rows'] == [1759, 3072]
    source = Path(__file__).resolve()
    write(folder / 'combo0compact_gate_selection_v1.json', dict(
        layers=[], native_compact_layers=list(range(36)), fixed_gate_cache_mib=0,
        shape=previous['shape'], qualified_rows=previous['qualified_rows'], decode=previous['decode'],
        memory_budget=previous['memory_budget'], reference_variant='marlin_visual_miss_wide_fast',
        activation='native_silu_and_mul_contiguous', timings_including_down=samples,
        reference_selection=parent_file.relative_to(ROOT).as_posix(), reference_selection_sha256=digest(parent_file),
        sources_sha256={**previous['sources_sha256'], source.relative_to(ROOT).as_posix(): digest(source)}))


if __name__ == '__main__':
    main()

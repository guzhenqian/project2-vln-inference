"""Freeze the 12-layer memory/latency tradeoff using the existing 23-layer kernel choices."""
from pathlib import Path

from navigation_stage2_common import ROOT, digest, read, write


def main():
    folder = ROOT / 'logs/navigation_w4a16_latency_20261205'
    prior = folder / 'combo23_gate_selection_v1.json'
    plan = read(prior)
    assert plan['layers'] == list(range(23)) and plan['native_compact_layers'] == list(range(23,36))
    assert all(group['selection'] == 'fused_interleaved' for group in plan['groups'].values())
    budget = plan['memory_budget']
    assert budget['per_layer_mib'] == 95 and budget['marlin_bytes'] == 1888727040
    plan.update(layers=list(range(12)), native_compact_layers=list(range(12,36)),
                reference_selection=prior.relative_to(ROOT).as_posix(), reference_selection_sha256=digest(prior),
                fixed_gate_cache_mib=12*95, gate_cache_reduction_vs_reference_mib=11*95)
    plan['sources_sha256'][Path(__file__).resolve().relative_to(ROOT).as_posix()] = digest(__file__)
    write(folder / 'combo12_gate_selection_v1.json', plan)


if __name__ == '__main__':
    main()

"""Marlin Decode and contiguous native SiLU output, with every Prefill gate retaining its original W4 projection."""
from navigation_w4a16_gate_service_20261205 import GateService,frontend


ARMS={'combo0compact_visual_miss_wide_fast':(frontend,'visual_miss_wide_fast')}
RUNTIME='navigation_w4a16_combo0compact_runtime_20261205.py'
SELECTION='logs/navigation_w4a16_latency_20261205/combo0compact_gate_selection_v1.json'
BINARY='tmp/w4a16_marlin_20261205/_C.abi3.so'
service=GateService(__file__,ARMS,RUNTIME,(
    'audit_w4a16_combo0compact_20261205.py','audit_w4a16_marlin_20261205.py','navigation_w4a16_marlin_runtime_20261205.py',
    'navigation_w4a16_marlin_20261205.py'),SELECTION,
    dict(combo0compact_runtime=RUNTIME,combo0compact_selection=SELECTION,marlin_binary=BINARY,
         combo0compact_evidence='w4a16_combo0compact_install.json and w4a16_combo0compact_request_*.json'),binary=BINARY)
source_hashes=service.source_hashes
extra_source_hashes=service.extra_source_hashes


def audit_combo0compact(directory,result):
    from audit_w4a16_combo0compact_20261205 import audit_combo0compact as verify
    return verify(directory,result)


if __name__=='__main__':
    service.main()

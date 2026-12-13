"""Marlin Decode with long Prefill gate fusion in twelve layers and native compact activation in the remaining layers."""
from navigation_w4a16_gate_service_20261205 import GateService,frontend


ARMS={'combo12_visual_miss_wide_fast':(frontend,'visual_miss_wide_fast')}
RUNTIME='navigation_w4a16_combo12_runtime_20261205.py'
SELECTION='logs/navigation_w4a16_latency_20261205/combo12_gate_selection_v1.json'
BINARY='tmp/w4a16_marlin_20261205/_C.abi3.so'
service=GateService(__file__,ARMS,RUNTIME,(
    'audit_w4a16_combo12_20261205.py','navigation_w4a16_gate_routes_20261205.py',
    'navigation_w4a16_marlin_runtime_20261205.py','navigation_w4a16_marlin_20261205.py',
    'navigation_w4a16_latency_kernel_20261205.py','navigation_w4a16_fused_gate_20261205.py'),
    SELECTION,dict(combo12_runtime=RUNTIME,combo12_selection=SELECTION,marlin_binary=BINARY,
                   combo12_evidence='w4a16_combo12_install.json and w4a16_combo12_request_*.json'),binary=BINARY)
source_hashes=service.source_hashes
extra_source_hashes=service.extra_source_hashes


def audit_combo12(directory,result):
    from audit_w4a16_combo12_20261205 import audit_combo12 as verify
    return verify(directory,result)


if __name__=='__main__':
    service.main()

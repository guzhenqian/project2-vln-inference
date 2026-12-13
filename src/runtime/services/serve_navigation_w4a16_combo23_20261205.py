"""Single-token Marlin Decode plus the frozen 23-layer long-Prefill selection."""
from navigation_w4a16_gate_service_20261205 import GateService,base,frontend


ARMS={
    'combo23': (base,'baseline'),
    'combo23_visual_miss_wide_fast': (frontend,'visual_miss_wide_fast'),
}
RUNTIME='navigation_w4a16_combo23_runtime_20261205.py'
SELECTION='logs/navigation_w4a16_latency_20261205/combo23_gate_selection_v1.json'
BINARY='tmp/w4a16_marlin_20261205/_C.abi3.so'
service=GateService(__file__,ARMS,RUNTIME,(
    'audit_w4a16_combo23_20261205.py','navigation_w4a16_gate_routes_20261205.py',
    'navigation_w4a16_marlin_runtime_20261205.py','navigation_w4a16_marlin_20261205.py',
    'navigation_w4a16_latency_kernel_20261205.py','navigation_w4a16_fused_gate_20261205.py'),
    SELECTION,dict(combo23_runtime=RUNTIME,combo23_selection=SELECTION,marlin_binary=BINARY,
                   combo23_evidence='w4a16_combo23_install.json and w4a16_combo23_request_*.json'),binary=BINARY)
source_hashes=service.source_hashes
extra_source_hashes=service.extra_source_hashes


def audit_combo(directory,result):
    from audit_w4a16_combo23_20261205 import audit_combo as verify
    return verify(directory,result)


if __name__=='__main__':
    service.main()

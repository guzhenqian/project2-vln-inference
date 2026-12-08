"""Exact long-Prefill gate fusion in 36 layers, with the original W4A16 Decode."""
from navigation_w4a16_gate_service_20261205 import GateService,base,frontend


ARMS={
    'fused36': (base,'baseline'),
    'fused36_visual_miss_wide_fast': (frontend,'visual_miss_wide_fast'),
}
RUNTIME='navigation_w4a16_fused36_runtime_20261205.py'
SELECTION='logs/navigation_w4a16_latency_20261205/fused36_gate_selection_v1.json'
service=GateService(__file__,ARMS,RUNTIME,(
    'audit_w4a16_fused36_20261205.py','navigation_w4a16_gate_routes_20261205.py',
    'navigation_w4a16_latency_kernel_20261205.py','navigation_w4a16_fused_gate_20261205.py'),
    SELECTION,dict(fused36_runtime=RUNTIME,fused36_selection=SELECTION,
                   fused36_evidence='w4a16_fused36_install.json and w4a16_fused36_request_*.json'))
source_hashes=service.source_hashes
extra_source_hashes=service.extra_source_hashes


def audit_fused36(directory,result):
    from audit_w4a16_fused36_20261205 import audit_fused36 as verify
    return verify(directory,result)


if __name__=='__main__':
    service.main()

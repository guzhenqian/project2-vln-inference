"""Compare a reusable signed-byte weight cache with the actual red-box W4A16 launch table."""
import argparse
from contextlib import ExitStack
import fcntl
import random
import statistics
import subprocess
from pathlib import Path

from navigation_stage2_common import GROUPS, ROOT, digest, read, write


PARTS = {'qkv': ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'),
         'o': ('self_attn.o_proj',), 'gate_up': ('mlp.gate_proj', 'mlp.up_proj'),
         'down': ('mlp.down_proj',)}
CONFIGS = [(32, 128, 4, 2), (64, 128, 4, 2), (64, 64, 4, 3), (128, 128, 8, 2)]


def probe(method, candidates, table_file):
    import torch
    from triton.runtime.errors import OutOfResources
    from safetensors import safe_open
    import navigation_w4a16_repair_kernels as baseline
    import navigation_w4a16_centered_prefill_20261205 as candidate
    table = read(table_file)['frozen_launch_table']
    weight_path = ROOT / GROUPS[method]['model'] / 'model.safetensors'
    weight_sha = digest(weight_path)
    assert table['model_weights_sha256'] == weight_sha and table['algorithm'] == method
    by_shape = {(e['k'], e['n']): e['configs'] for e in table['shapes']}
    torch.manual_seed(7)
    order = random.Random(7)
    rows = []
    choices = {}
    with safe_open(str(weight_path), framework='pt', device='cpu') as weights, torch.inference_mode():
        for layer in (0, 18):
            for label, parts in PARTS.items():
                def load(suffix):
                    return torch.cat([weights.get_tensor(f'model.language_model.layers.{layer}.{part}.{suffix}')
                                      for part in parts], dim=1).contiguous().cuda()
                qw, scales, qz = (load(s) for s in ('qweight','scales','qzeros'))
                k, n = qw.shape[0], scales.shape[1]
                caches = {l: candidate.prepare(qw, scales, qz, l) for l in ('expanded_kn','expanded_nk')}
                for typical_m in (701, 2815):
                    m = typical_m if layer == 0 else typical_m - 5
                    x = torch.randn((m,k), device='cuda', dtype=torch.float16)
                    cfg = baseline._config_from_kwargs(by_shape[k,n][str(typical_m)])
                    def original():
                        return baseline._launch(x, qw, scales, qz, baseline._generic_jit, cfg)
                    ref = original()
                    tested = list(candidates) if layer == 0 else [choices[label,typical_m]]
                    ops = {'baseline': original}
                    valid = {}
                    for name in tested:
                        layout, *config = candidates[name]
                        def op(layout=layout, config=config):
                            return candidate.linear(x, caches[layout], *config)
                        try:
                            y = op()
                        except OutOfResources as error:
                            valid[name] = dict(exact=False, rejected=str(error))
                            continue
                        ops[name] = op
                        valid[name] = dict(exact=torch.equal(y.view(torch.int16), ref.view(torch.int16)),
                                           max_abs=float((y.float()-ref.float()).abs().max()))
                    times = {key: [] for key in ops}
                    keys = list(ops)
                    for fn in ops.values():
                        for _ in range(3):
                            fn()
                    torch.cuda.synchronize()
                    for _ in range(9):
                        order.shuffle(keys)
                        for key in keys:
                            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                            start.record()
                            for _ in range(3):
                                ops[key]()
                            end.record()
                            end.synchronize()
                            times[key].append(start.elapsed_time(end)/3)
                    med = {key: statistics.median(vals) for key, vals in times.items()}
                    if layer == 0:
                        eligible = [key for key in tested if valid[key]['exact']]
                        choices[label,typical_m] = min(eligible or [k for k in tested if k in med], key=med.get)
                    selected = choices[label,typical_m]
                    rows.append(dict(layer=layer, projection=label, m=m, n=n, k=k, typical_m=typical_m,
                                     source_weight_sha256=weight_sha, exact_checks=valid, times_ms=times,
                                     median_ms=med, selected=selected,
                                     reduction_pct=100*(1-med[selected]/med['baseline'])))
                    print(method, layer, label, m, selected, round(rows[-1]['reduction_pct'],2),
                          valid[selected], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=('awq', 'gptq'), default=['awq','gptq'])
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as stack:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            h = stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                            '--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        meta = read(ROOT/'reports/navigation_reuse_audit_20261201.json')
        candidates = {f'{layout}_{bm}_{bn}_{w}_{s}': [layout,bm,bn,w,s]
                      for layout in ('expanded_kn','expanded_nk') for bm,bn,w,s in CONFIGS}
        run = dict(configs=candidates, seed=7, model_stage='W4A16 Prefill; Decode unchanged',
                   test='Layer 0 screen, layer 18 confirmation at held-out input lengths; FP16 activations.',
                   weights='Lossless signed byte difference of original uint4 and group zero; FP16 scale during dot.',
                   sources={p:digest(ROOT/'checks'/p) for p in ('navigation_w4a8_opt_kernels_20261130.py',
                            'navigation_w4a16_centered_prefill_20261205.py',Path(__file__).name)}, methods={})
        for method in args.methods:
            service = ROOT/meta['selected_groups'][method+'_w4a16']['service']['service']
            run['methods'][method] = probe(method, candidates, service/'repair_execution_audit.json')
            write(out/(method+'.json'),run['methods'][method])
        run['status']='complete'
        write(out/'result.json',run)


if __name__ == '__main__':
    main()

"""Audit TurboMind's groupwise U4 dequantization against the frozen W4A16 operands on CPU."""
import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from navigation_stage2_common import GROUPS, ROOT, write
from probe_w4a16_centered_prefill_20261205 import PARTS


def unpack(packed):
    shifts = np.array([0, 16, 4, 20, 8, 24, 12, 28], dtype=np.int32)
    return ((packed[..., None] >> shifts) & 15).reshape(packed.shape[0], -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    rows = []
    for method in ('awq','gptq'):
        path = ROOT/GROUPS[method]['model']/'model.safetensors'
        with safe_open(str(path), framework='numpy') as weights:
            for layer in (0,18):
                for label, parts in PARTS.items():
                    different = total = 0
                    max_diff = 0.
                    for part in parts:
                        base = f'model.language_model.layers.{layer}.{part}.'
                        packed = weights.get_slice(base+'qweight')
                        scales = weights.get_tensor(base+'scales')
                        zeros = unpack(weights.get_tensor(base+'qzeros'))
                        for group in range(len(scales)):
                            q = unpack(packed[group*128:(group+1)*128]).astype(np.float32)
                            s = scales[group].astype(np.float32)
                            z = zeros[group].astype(np.float32)
                            original = ((q-z)*s).astype(np.float16)
                            affine_bias = (-z*s).astype(np.float16).astype(np.float32)
                            alternative = (q*s+affine_bias).astype(np.float16)
                            different += int(np.count_nonzero(original!=alternative))
                            total += q.size
                            max_diff = max(max_diff, float(np.abs(alternative-original).max()))
                    rows.append(dict(method=method, layer=layer, projection=label, total=total,
                                     different=different, max_abs=max_diff))
                    print(method, layer, label, different, total, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, dict(rows=rows, group_size=128, implementation='TurboMind v0.11.1',
                    reference='(q-z)*scale rounded to FP16',
                    alternative='FP16 fma(q,scale,FP16(-z*scale))'))


if __name__ == '__main__':
    main()

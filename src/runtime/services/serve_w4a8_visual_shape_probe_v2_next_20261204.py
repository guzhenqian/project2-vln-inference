"""One excluded native-9 CUDA call: compare each visual operator locally on its own real inputs."""
import argparse
from functools import wraps
import hashlib
import inspect as pyinspect
import json
from pathlib import Path
import time


def install(directory):
    import torch
    from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLVisionModel
    model_type = pyinspect.unwrap(Qwen3VLVisionModel)
    assert isinstance(model_type, type) and issubclass(model_type,torch.nn.Module)
    original = model_type.forward
    receipt = directory/'visual_local_shape_probe.json'
    subcounts = (9, 1, 2, 3, 4, 5, 6, 7, 8)

    @wraps(original)
    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb, pos_embeds):
        if receipt.exists() or cu_seqlens.numel() != 9 or hidden_states.shape[0] != 10800:
            return original(self, hidden_states, cu_seqlens, rotary_pos_emb, pos_embeds)
        assert cu_seqlens.tolist() == [1200*i for i in range(1,10)]
        running = False
        results = {}
        handles = []
        preserved = {}

        def private(value):
            if isinstance(value, torch.Tensor):
                if 0 in value.stride():
                    return value.clone()
                return torch.empty_strided(value.size(), value.stride(), dtype=value.dtype, device=value.device).copy_(value)
            if isinstance(value, (tuple,list)):
                return type(value)(private(t) for t in value)
            return value

        def snapshot(name):
            def pre(module,args,kwargs):
                if not running and name.endswith('apply_rotary_pos_emb'):
                    preserved[name] = (tuple(private(t) for t in args),{k:private(v) for k,v in kwargs.items()})
            return pre

        def hook(name):
            def inspect(module, args, kwargs, output):
                nonlocal running
                if running:
                    return
                running = True
                try:
                    def part(tensor,count):
                        assert tensor.shape[0] % 9 == 0
                        return tensor[:tensor.shape[0]//9*count]

                    args, kwargs = preserved.pop(name, (args,kwargs))
                    refs = list(output) if isinstance(output,(list,tuple)) else [output]
                    matches = {}
                    for count in subcounts:
                        inputs = [private(part(value,count)) for value in args]
                        subset = {}
                        for key,value in kwargs.items():
                            if key == 'cu_seqlens':
                                subset[key] = private(value[:count+1])
                            elif key == 'rotary_pos_emb':
                                subset[key] = tuple(private(part(t,count)) for t in value)
                            elif isinstance(value,torch.Tensor):
                                subset[key] = private(part(value,count))
                            else:
                                subset[key] = value
                        candidate = module.forward(*inputs, **subset)
                        actual = list(candidate) if isinstance(candidate,(list,tuple)) else [candidate]
                        assert len(actual) == len(refs)
                        pairs = [(a,part(r,count)) for a,r in zip(actual,refs)]
                        assert all(a.shape == b.shape and a.dtype == b.dtype for a,b in pairs)
                        matches[count] = all(torch.equal(a.contiguous().view(torch.uint8),
                                                         b.contiguous().view(torch.uint8)) for a,b in pairs)
                    results[name] = dict(type=type(module).__name__, input_shape=list(args[0].shape),
                                         bitwise_by_prefix_count=matches)
                finally:
                    running = False
            return inspect

        layers = (0,len(self.blocks)//2,len(self.blocks)-1)
        names = {'patch_embed.proj','merger.norm','merger.linear_fc1','merger.linear_fc2'}
        for mid in range(len(self.deepstack_merger_list)):
            names.update(f'deepstack_merger_list.{mid}.{n}' for n in ('norm','linear_fc1','linear_fc2'))
        for i in layers:
            names.update(f'blocks.{i}.{n}' for n in ('norm1','norm2','attn','attn.qkv','attn.proj',
                         'attn.apply_rotary_pos_emb','attn.attention','mlp.linear_fc1','mlp.linear_fc2'))
        named = dict(self.named_modules())
        assert names.issubset(named), sorted(names.difference(named))
        try:
            for name in sorted(names):
                handles.append(named[name].register_forward_pre_hook(snapshot(name),with_kwargs=True))
                handles.append(named[name].register_forward_hook(hook(name),with_kwargs=True))
            started = time.perf_counter()
            output = original(self,hidden_states,cu_seqlens,rotary_pos_emb,pos_embeds)
            assert set(results) == names
            data = dict(scope='Diagnostic only, no timings. Each subset uses the native 9-image immediate '
                        'upstream activations. This isolates local shape dependence before errors propagate.',
                        native_images=9, grid=[1,30,40], layers=layers, elapsed_probe_s=time.perf_counter()-started,
                        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), modules=results)
            with receipt.open('x',encoding='utf-8') as handle:
                json.dump(data,handle,indent=2)
            return output
        finally:
            for handle in handles:
                handle.remove()

    model_type.forward = forward


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run-dir',type=Path,required=True)
    args,_ = parser.parse_known_args()
    import serve_navigation_w4a8_decode_groupmajor_20261204 as service
    install(args.run_dir)
    service.main()

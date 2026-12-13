"""Exact FP16-intermediate SiLU/multiply plus original per-row A8 quantization.

The optional FP16 output exists only for numerical validation. Deployment can
consume the prequantized A8 pair directly and omit the intermediate copy.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _silu_a8(GU,Q,S,H,K:tl.constexpr,BK:tl.constexpr,EMIT_HALF:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BK)
    gate=tl.load(GU+row*(2*K)+col,col<K,0).to(tl.float32)
    up=tl.load(GU+row*(2*K)+K+col,col<K,0).to(tl.float32)
    # Match lmdeploy 0.11.1 CUDA activation.py, including the original FP16
    # intermediate store rounding before the downstream FP32 quantizer load.
    gate=gate/(1+tl.math.exp(-gate))
    half=(gate*up).to(tl.float16)
    x=half.to(tl.float32)
    if EMIT_HALF:
        tl.store(H+row*K+col,half,col<K)
    scale=tl.maximum(tl.max(tl.abs(x),0)*(1.0/127),1.e-8)
    rounded=tl.inline_asm_elementwise('cvt.rni.s32.f32 $0, $1;','=r,f',
        [tl.div_rn(x,scale)],dtype=tl.int32,is_pure=True,pack=1)
    quantized=tl.minimum(tl.maximum(rounded,-127),127)
    tl.store(Q+row*K+col,quantized.to(tl.int8),col<K)
    tl.store(S+row,scale)


def quantize(gate_up,emit_half=False):
    assert gate_up.ndim==2 and gate_up.dtype==torch.float16 and gate_up.is_cuda and gate_up.is_contiguous()
    m,width=gate_up.shape
    assert width%256==0 and 1<=m<=3072
    k=width//2
    quantized=torch.empty((m,k),dtype=torch.int8,device=gate_up.device)
    scales=torch.empty((m,),dtype=torch.float32,device=gate_up.device)
    half=torch.empty((m,k),dtype=torch.float16,device=gate_up.device) if emit_half else quantized
    _silu_a8[(m,)](gate_up,quantized,scales,half,k,triton.next_power_of_2(k),emit_half,num_warps=8,num_stages=1)
    return (quantized,scales,half) if emit_half else (quantized,scales)

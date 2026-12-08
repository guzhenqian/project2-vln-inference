"""Marlin 0.6.6.post1 U4 / FP16 route for the project's asymmetric AWQ-layout tensors."""
from pathlib import Path

from navigation_stage2_common import digest


BINARY = Path('/tmp/project2_w16_native_20261205/vllm/_C.abi3.so')
BINARY_SHA256 = '897cc00d7ae21215ff925869f35ada1698230bd2f7300f04e590d02a0a39df23'
UINT4_TYPE_ID = 1125899906843648


def load():
    import torch
    if digest(BINARY)!=BINARY_SHA256:
        raise RuntimeError('Expected the isolated vLLM 0.6.6.post1 official wheel binary')
    torch.ops.load_library(str(BINARY))


def prepare(qw,scales,qz):
    import torch
    k,n=qw.shape[0],scales.shape[1]
    assert scales.shape==(k//128,n) and qz.shape==(k//128,n//8) and qw.shape==(k,n//8)
    assert scales.dtype==torch.float16 and qw.dtype==qz.dtype==torch.int32
    w=torch.ops._C.awq_marlin_repack(qw,k,n,4)
    # Group128 scales and zeros use Marlin's 8x8 transpose across groups of 64 output columns.
    perm=torch.arange(64,device=qw.device).view(8,8).T.reshape(-1)
    s=scales.view(-1,64)[:,perm].reshape_as(scales).contiguous()
    read_shift=torch.tensor([0,16,4,20,8,24,12,28],device=qw.device,dtype=torch.int32)
    z=((qz[...,None]>>read_shift)&15).reshape(-1,64)[:,perm].reshape(-1,8)
    interleave=torch.tensor([0,2,4,6,1,3,5,7],device=qw.device)
    write_shift=torch.arange(0,32,4,device=qw.device,dtype=torch.int32)
    packed=(z[:,interleave]<<write_shift).sum(1,dtype=torch.int32).reshape_as(qz).contiguous()
    empty=qw.new_empty(0)
    work=qw.new_zeros(n//64*16)
    return (w,s,packed,empty,work,k,n)


def forward(x,state):
    import torch
    w,s,zeros,empty,work,k,n=state
    return torch.ops._C.gptq_marlin_gemm(x,w,s,zeros,empty,empty,work,UINT4_TYPE_ID,
                                          x.shape[0],n,k,True,True,True,False)

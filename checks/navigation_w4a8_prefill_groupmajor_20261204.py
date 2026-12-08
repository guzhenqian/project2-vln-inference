"""Layout-only Prefill candidate over exact existing centered INT8 values.

Physical [N,K] becomes [K/128,N,128]. Original A8 quantizer, INT32
group dot, sequential FP32 accumulation and split1 remain unchanged.
"""
import torch
import triton
import triton.language as tl
import navigation_w4a8_opt_kernels_20261130 as original


def prepare_groupmajor(expanded):
    assert expanded.layout=='expanded_nk'
    k,n=expanded.k,expanded.n
    weight=expanded.weight.view(n,k//128,128).permute(1,0,2).contiguous()
    assert torch.equal(weight.permute(1,0,2),expanded.weight.view(n,k//128,128))
    return original.PreparedWeight(weight,expanded.scales,expanded.zeros,k,n,
        'expanded_groupmajor',weight.numel()*weight.element_size())


@triton.jit(do_not_specialize=['M'])
def _linear_groupmajor(A,AS,W,S,Y,M,K:tl.constexpr,N:tl.constexpr,
                      BM:tl.constexpr,BN:tl.constexpr,GROUP_M:tl.constexpr):
    pid=tl.program_id(0)
    m_tiles,n_tiles=tl.cdiv(M,BM),tl.cdiv(N,BN)
    tile_group=pid//(GROUP_M*n_tiles)
    first_m=tile_group*GROUP_M
    group_m=tl.minimum(m_tiles-first_m,GROUP_M)
    within_group=pid%(GROUP_M*n_tiles)
    row_tile=first_m+within_group%group_m
    column_tile=within_group//group_m
    rows=row_tile*BM+tl.arange(0,BM)
    cols=column_tile*BN+tl.arange(0,BN)
    ks=tl.arange(0,128)
    groups:tl.constexpr=K//128
    acc=tl.zeros((BM,BN),tl.float32)
    for group in range(groups):
        k=group*128+ks
        a=tl.load(A+rows[:,None]*K+k[None,:],rows[:,None]<M,0)
        b=tl.load(W+(group*N+cols[None,:])*128+ks[:,None],cols[None,:]<N,0)
        weight_scale=tl.load(S+group*N+cols,cols<N,0)
        partial=tl.dot(a,b,out_dtype=tl.int32).to(tl.float32)
        acc+=partial*weight_scale[None,:].to(tl.float32)
    row_scale=tl.load(AS+rows,rows<M,0)
    acc*=row_scale[:,None]
    tl.store(Y+rows[:,None]*N+cols[None,:],acc.to(tl.float16),
             (rows[:,None]<M)&(cols[None,:]<N))


def linear(x,prepared,config):
    cfg=original.validated_config(config)
    assert cfg['split_k']==1 and prepared.layout=='expanded_groupmajor'
    a,activation_scales=original.quantize_activations(x)
    m,k=a.shape;n=prepared.n
    assert k==prepared.k and prepared.weight.shape==(k//128,n,128)
    assert prepared.weight.is_contiguous() and prepared.weight.dtype==torch.int8
    out=torch.empty((m,n),device=a.device,dtype=torch.float16)
    _linear_groupmajor[(triton.cdiv(m,cfg['bm'])*triton.cdiv(n,cfg['bn']),)](
        a,activation_scales,prepared.weight,prepared.scales,out,m,k,n,cfg['bm'],cfg['bn'],cfg['group_m'],
        num_warps=cfg['num_warps'],num_stages=cfg['num_stages'])
    return out

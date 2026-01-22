import triton
import torch
import math
import triton.language as tl

from jaxtyping import Float
from torch     import Tensor
from einops    import rearrange

@triton.jit
def _load_with_dynamic_mask(pointer, mn_mask, d_mask, other, EVEN_MN, EVEN_HEAD_DIM):
    """Triton JIT 内联辅助函数"""
    if EVEN_MN:
        if EVEN_HEAD_DIM:
            return tl.load(pointer=pointer)
        else:
            return tl.load(pointer=pointer, mask=d_mask, other=other)
    else:
        if EVEN_HEAD_DIM:
            return tl.load(pointer=pointer, mask=mn_mask, other=other)
        else:
            return tl.load(pointer=pointer, mask=(mn_mask & d_mask), other=other)

@triton.jit
def _store_with_dynamic_mask(pointer, mn_mask, d_mask, value, EVEN_MN, EVEN_HEAD_DIM):
    """Triton JIT 内联辅助函数"""
    if EVEN_MN:
        if EVEN_HEAD_DIM:
            tl.store(pointer=pointer, value=value)
        else:
            tl.store(pointer=pointer, mask=d_mask, value=value)
    else:
        if EVEN_HEAD_DIM:
            tl.store(pointer=pointer, mask=mn_mask, value=value)
        else:
            tl.store(pointer=pointer, mask=(mn_mask & d_mask), value=value)

@triton.jit
def _add_with_dynamic_mask(pointer, mn_mask, d_mask, value, EVEN_MN, EVEN_HEAD_DIM):
    """Triton JIT 内联辅助函数"""
    if EVEN_MN:
        if EVEN_HEAD_DIM:
            tl.atomic_add(pointer=pointer, val=value)
        else:
            tl.atomic_add(pointer=pointer, mask=d_mask, val=value)
    else:
        if EVEN_HEAD_DIM:
            tl.atomic_add(pointer=pointer, mask=mn_mask, val=value)
        else:
            tl.atomic_add(pointer=pointer, mask=(mn_mask & d_mask), val=value)


@triton.jit
def flash_attn_bwd_kernel(
    softmax_scale,

    Q, K, V, LSE,

    stride_qb,   stride_qm,   stride_qh,
    stride_kb,   stride_kn,   stride_kh,
    stride_vb,   stride_vn,   stride_vh,
    stride_lseb, stride_lseh,


    dQ,dK,dV,dO,D,
    stride_dqb, stride_dqm, stride_dqh,
    stride_dkb, stride_dkn, stride_dkh,
    stride_dvb, stride_dvn, stride_dvh,
    stride_dob, stride_dom, stride_doh,
    stride_Db,  stride_Dh,


    EVEN_M:          tl.constexpr,
    EVEN_N:          tl.constexpr,
    EVEN_HEAD_DIM:   tl.constexpr,

    seq_q_len:       tl.constexpr,
    seq_k_len:       tl.constexpr,

    nhead:           tl.constexpr,
    ndim:            tl.constexpr,
    BLOCK_M:         tl.constexpr,
    BLOCK_N:         tl.constexpr,
    BLOCK_HEAD_DIM:  tl.constexpr,

    IS_CAUSAL:       tl.constexpr
):
    
    start_n  = tl.program_id(0)
    off_hb   = tl.program_id(1)

    offs_n = tl.arange(0,BLOCK_N)
    offs_m = tl.arange(0,BLOCK_M)
    offs_d = tl.arange(0,BLOCK_HEAD_DIM)

    off_b  = off_hb // nhead
    off_h  = off_hb  % nhead

    k_ptr   = K  + (off_b * stride_kb)  + (off_h * stride_kh)  + (start_n * BLOCK_N + offs_n[:,None]) * stride_kn  + offs_d[None,:]
    v_ptr   = V  + (off_b * stride_vb)  + (off_h * stride_vh)  + (start_n * BLOCK_N + offs_n[:,None]) * stride_vn  + offs_d[None,:] 
    q_ptr   = Q  + (off_b * stride_qb)  + (off_h * stride_qh)  + offs_m[:,None] * stride_qm  + offs_d[None,:]
    
    lse_ptr = LSE + (off_b * stride_lseb) + (off_h * stride_lseh) + offs_m
    D_ptr   = D   + (off_b * stride_Db)   + (off_h * stride_Dh)   + offs_m

    do_ptr  = dO + (off_b * stride_dob) + (off_h * stride_doh) + offs_m[:,None] * stride_dom + offs_d[None,:]
    dv_ptr  = dV + (off_b * stride_dvb) + (off_h * stride_dvh) + (start_n * BLOCK_N + offs_n[:,None]) * stride_dvn + offs_d[None,:]  

    dk_ptr  = dK + (off_b * stride_dkb) + (off_h * stride_dkh) + (start_n * BLOCK_N + offs_n[:,None]) * stride_dkn + offs_d[None,:] 
    dq_ptr  = dQ + (off_b * stride_dqb) + (off_h * stride_dqh) + offs_m[:,None] * stride_dqm + offs_d[None,:]
    

    dv_j    = tl.zeros([BLOCK_N,BLOCK_HEAD_DIM],dtype = tl.float32)
    dk_j     = tl.zeros([BLOCK_N, BLOCK_HEAD_DIM], dtype = tl.float32)
    

    k = _load_with_dynamic_mask(
        pointer  = k_ptr,
        mn_mask  = (offs_n[:,None] + start_n * BLOCK_N) < seq_k_len,
        d_mask   = offs_d[None,:] < ndim,
        other    = 0,
        EVEN_MN  = EVEN_M & EVEN_N,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )

    v = _load_with_dynamic_mask(
        pointer = v_ptr,
        mn_mask = (offs_n[:,None] + start_n * BLOCK_N) < seq_k_len,
        d_mask  = offs_d[None,:] < ndim,
        other   = 0,
        EVEN_MN = EVEN_M & EVEN_N,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )

    begin_m = BLOCK_N * start_n if IS_CAUSAL else 0
    for start_m in range(begin_m, seq_q_len, BLOCK_M):
        q = _load_with_dynamic_mask(
            pointer = q_ptr + start_m * stride_qm,
            mn_mask = (offs_m[:,None] + start_m) < seq_q_len,
            d_mask  = offs_d[None,:] < ndim,
            other   = 0,
            EVEN_MN = EVEN_M & EVEN_N,
            EVEN_HEAD_DIM = EVEN_HEAD_DIM
        )

        do = _load_with_dynamic_mask(
            pointer = do_ptr + start_m * stride_dom,
            mn_mask = (offs_m[:,None] + start_m) < seq_q_len,
            d_mask  = offs_d[None,:] < ndim,
            other   = 0.0,
            EVEN_MN = EVEN_M & EVEN_N,
            EVEN_HEAD_DIM = EVEN_HEAD_DIM
        )



        lse_i = tl.load(
            pointer = lse_ptr + start_m
        )

        D_i = tl.load(
            pointer = D_ptr + start_m
        )


        S_ij  = tl.dot(q,tl.trans(k),allow_tf32=False)
        
        if not EVEN_N:
            S_ij += tl.where(condition = (offs_n[None,:] + start_n * BLOCK_N) < seq_k_len, x = 0, y = float("-inf"))

        if IS_CAUSAL:
            S_ij += tl.where(condition =  (offs_n[None,:] + BLOCK_N * start_n) <=  start_m + offs_m[:,None], x = 0, y = float("-inf"))

        # Compute the dV
        P_ij  = tl.exp(S_ij * softmax_scale - lse_i[:,None])





        dv_j += tl.dot(tl.trans(P_ij),do, allow_tf32=False)


        # Compute the dP
        dP_ij = tl.dot(do,tl.trans(v),allow_tf32=False)
        dS_ij = (P_ij * (dP_ij - D_i[:,None]) * softmax_scale).to(q.dtype)


        # Compute the dK
        dk_j += tl.dot(tl.trans(dS_ij),q,allow_tf32=False)
        # dq_ij = tl.zeros([BLOCK_M, BLOCK_HEAD_DIM], dtype = tl.float32)
        dq_ij = tl.dot(dS_ij,k,allow_tf32=False)

        _add_with_dynamic_mask(
            pointer = dq_ptr + start_m * stride_dqm,
            mn_mask = offs_m[:,None] + start_m < seq_q_len,
            d_mask  = offs_d[None,:] < ndim,
            value   = dq_ij,
            EVEN_MN = EVEN_M & EVEN_N,
            EVEN_HEAD_DIM = EVEN_HEAD_DIM
        )        
        
    # store k,v
    _store_with_dynamic_mask(
        pointer = dk_ptr,
        mn_mask = (offs_n[:,None] + start_n * BLOCK_N) < seq_k_len,
        d_mask  = offs_d[None,:] < ndim,
        value   = dk_j,
        EVEN_MN = EVEN_M & EVEN_N,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )

    _store_with_dynamic_mask(
        pointer = dv_ptr,
        mn_mask = (offs_n[:,None] + start_n * BLOCK_N) < seq_k_len,
        d_mask  = offs_d[None,:] < ndim,
        value = dv_j,
        EVEN_MN = EVEN_M & EVEN_N,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )


@triton.jit
def _bwd_process_do_o_dot(
    O,dO,
    stride_ob,  stride_om,  stride_oh,
    stride_dob, stride_dom, stride_doh,

    D,
    stride_db,  stride_dh,

    seq_q_len:      tl.constexpr,
    ndim:           tl.constexpr,
    nhead:          tl.constexpr,

    EVEN_M:         tl.constexpr,
    EVEN_HEAD_DIM:  tl.constexpr,


    BLOCK_M:        tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr
):
    start_m = tl.program_id(0)
    off_hb  = tl.program_id(1)

    off_h   = off_hb % nhead
    off_b   = off_hb // nhead


    offs_m  = tl.arange(0,BLOCK_M)
    offs_d  = tl.arange(0,BLOCK_HEAD_DIM)

    o_ptr  = O  + (off_b * stride_ob)  + (off_h * stride_oh)  +  (start_m * BLOCK_M + offs_m[:,None]) * stride_om  + offs_d[None,:]
    do_ptr = dO + (off_b * stride_dob) + (off_h * stride_doh) +  (start_m * BLOCK_M + offs_m[:,None]) * stride_dom + offs_d[None,:]
    d_ptr  = D  + (off_b * stride_db)  + (off_h * stride_dh)  +  (start_m * BLOCK_M + offs_m)
    o = _load_with_dynamic_mask(
        pointer = o_ptr,
        mn_mask = start_m * BLOCK_M + offs_m[:,None] < seq_q_len,
        d_mask  = offs_d[None,:] < ndim,
        other   = 0.0,
        EVEN_MN = EVEN_M,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )

    do = _load_with_dynamic_mask(
        pointer = do_ptr,
        mn_mask = start_m * BLOCK_M + offs_m[:,None] < seq_q_len,
        d_mask  = offs_d[None,:] < ndim,
        other   = 0.0,
        EVEN_MN = EVEN_M,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )

    d_i = tl.sum(o * do, axis = -1)     # (BLOCK_M,)
    
    if EVEN_M:
        tl.store(
            pointer = d_ptr,
            value   = d_i
        )
    else:
        tl.store(
            pointer = d_ptr,
            value   = d_i,
            mask    = (start_m * BLOCK_M + offs_m) < seq_q_len
        )
    

def standard_bwd(Q, K, V, O, dO, LSE, is_causal=False):
    """
    标准反向传播实现
    """
    b, n_q, h, d = Q.shape
    _, n_k, _, _ = K.shape
    softmax_scale = 1 / math.sqrt(d)
    
    Q_reshaped = rearrange(Q, "b n h d -> b h n d")
    K_reshaped = rearrange(K, "b n h d -> b h n d")
    V_reshaped = rearrange(V, "b n h d -> b h n d")
    O_reshaped = rearrange(O, "b n h d -> b h n d")
    dO_reshaped = rearrange(dO, "b n h d -> b h n d")
    
    # LSE 已经是 [b, h, n] 格式
    LSE_reshaped = LSE  # [b, h, n]
    
    # 计算 D = sum(O * dO)
    D = (O_reshaped * dO_reshaped).sum(dim=-1)  # [b, h, n_q]
    
    # 计算 S = Q @ K^T * scale
    S = Q_reshaped @ K_reshaped.transpose(-1, -2) * softmax_scale  # [b, h, n_q, n_k]
    
    # 应用 causal mask
    if is_causal:
        causal_mask = torch.triu(torch.ones(n_q, n_k, device=Q.device), diagonal=1).bool()
        S = S.masked_fill(causal_mask, float('-inf'))
    
    # 使用传入的 LSE 计算 P
    P = torch.exp(S - LSE_reshaped.unsqueeze(-1))  # [b, h, n_q, n_k]
    
    # 计算 dV = P^T @ dO
    dV = P.transpose(-1, -2) @ dO_reshaped  # [b, h, n_k, d]
    
    # 计算 dP = dO @ V^T
    dP = dO_reshaped @ V_reshaped.transpose(-1, -2)  # [b, h, n_q, n_k]
    
    # 计算 dS = P * (dP - D) * scale
    dS = P * (dP - D.unsqueeze(-1)) * softmax_scale  # [b, h, n_q, n_k]
    
    # 计算 dK = dS^T @ Q
    dK = dS.transpose(-1, -2) @ Q_reshaped  # [b, h, n_k, d]
    
    # 计算 dQ = dS @ K
    dQ = dS @ K_reshaped  # [b, h, n_q, d]

    dQ = rearrange(dQ, "b h n d -> b n h d")
    dK = rearrange(dK, "b h n d -> b n h d")
    dV = rearrange(dV, "b h n d -> b n h d")
    
    return dQ, dK, dV

def flash_attn_bwd(Q, K, V, O, dO, LSE, is_causal=False):
    assert Q.is_cuda and K.is_cuda and V.is_cuda and dO.is_cuda and LSE.is_cuda and O.is_cuda

    nbatch, seq_q_len, nhead, ndim = Q.shape
    _,      seq_k_len, _,     _    = K.shape

    # LSE 已经是 [b, h, n] 格式
    assert LSE.shape == (nbatch, nhead, seq_q_len), f"Expected LSE shape ({nbatch}, {nhead}, {seq_q_len}), got {LSE.shape}"

    softmax_scale = 1 / math.sqrt(ndim)

    dQ = torch.zeros_like(Q)
    dK = torch.zeros_like(K)
    dV = torch.zeros_like(V)

    BLOCK_N   = 32
    BLOCK_M   = 32
    BLOCK_HEAD_DIM = max(triton.next_power_of_2(ndim), 16)


    seq_q_rounded = math.ceil(seq_q_len / BLOCK_M) * BLOCK_M
    D             = torch.zeros((nbatch, nhead, seq_q_rounded),dtype = Q.dtype,device = Q.device)

    grid = (triton.cdiv(seq_q_len,BLOCK_M), nhead * nbatch)
    _bwd_process_do_o_dot[grid](
        O,dO,
        O.stride(0),  O.stride(1),  O.stride(2),
        dO.stride(0), dO.stride(1), dO.stride(2),
        
        D,
        D.stride(0), D.stride(1),

        seq_q_len       = seq_q_len,
        
        ndim            = ndim,
        nhead           = nhead,

        EVEN_M          = (seq_q_len % BLOCK_M == 0),
        EVEN_HEAD_DIM   = (ndim == BLOCK_HEAD_DIM),

        BLOCK_M         = BLOCK_M,
        BLOCK_HEAD_DIM  = BLOCK_HEAD_DIM,
    )


    grid = (triton.cdiv(seq_k_len, BLOCK_N), nbatch * nhead)

    flash_attn_bwd_kernel[grid](
        softmax_scale,
        Q, K, V, LSE,
        Q.stride(0),  Q.stride(1),  Q.stride(2),
        K.stride(0),  K.stride(1),  K.stride(2),
        V.stride(0),  V.stride(1),  V.stride(2),
        LSE.stride(0), LSE.stride(1),  # 传递 3 个 stride

        dQ, dK, dV, dO, D,
        dQ.stride(0), dQ.stride(1), dQ.stride(2),
        dK.stride(0), dK.stride(1), dK.stride(2),
        dV.stride(0), dV.stride(1), dV.stride(2),
        dO.stride(0), dO.stride(1), dO.stride(2),
        D.stride(0),  D.stride(1), # 传递 3 个 stride

        seq_q_len=seq_q_len,
        seq_k_len=seq_k_len,

        nhead=nhead,
        ndim=ndim,
        
        BLOCK_N=BLOCK_N,
        BLOCK_M=BLOCK_M,
        BLOCK_HEAD_DIM=BLOCK_HEAD_DIM,

        EVEN_M=(seq_q_len % BLOCK_M) == 0,
        EVEN_N=(seq_k_len % BLOCK_N) == 0,
        EVEN_HEAD_DIM=(ndim % BLOCK_HEAD_DIM) == 0,
        IS_CAUSAL=is_causal
    )

    return dQ, dK, dV

if __name__ == "__main__":
    torch.manual_seed(42)
    
    batch_size, seq_q_len, nhead, ndim = 4, 32, 12, 64
    seq_k_len = 32

    Q   = torch.rand((batch_size, seq_q_len, nhead, ndim), device='cuda', dtype=torch.float32)
    K   = torch.rand((batch_size, seq_k_len, nhead, ndim), device='cuda', dtype=torch.float32)
    V   = torch.rand((batch_size, seq_k_len, nhead, ndim), device='cuda', dtype=torch.float32)
    dO  = torch.rand((batch_size, seq_q_len, nhead, ndim), device='cuda', dtype=torch.float32)
    is_causal_choice = True

    from fused_attn_fwd import flash_attn_fwd
    
    O, LSE = flash_attn_fwd(Q, K, V, is_causal=is_causal_choice)

    print("=" * 60)
    print("诊断信息：")
    print(f"LSE shape: {LSE.shape}, strides: {LSE.stride()}")
    print(f"D will be shape: [b, h, n]")
    print("=" * 60)

    dQ_OFFICIAL, dK_OFFICIAL, dV_OFFICIAL = standard_bwd(
        Q, K, V, O, dO, LSE, is_causal=is_causal_choice
    )

    dQ, dK, dV = flash_attn_bwd(
        Q, K, V, O, dO, LSE, is_causal=is_causal_choice
    )

    print("\ndK comparison:")
    print(dK[0, 0, 0, :10])
    print(dK_OFFICIAL[0, 0, 0, :10])
    
    err_q = torch.abs(dQ - dQ_OFFICIAL).mean()
    err_k = torch.abs(dK - dK_OFFICIAL).mean()
    err_v = torch.abs(dV - dV_OFFICIAL).mean()

    print(f"\nMean Errors:")
    print(f"dQ error: {err_q:.6e}")
    print(f"dK error: {err_k:.6e}")
    print(f"dV error: {err_v:.6e}")
    
    print(f"\nMax Errors:")
    print(f"dQ max error: {torch.abs(dQ - dQ_OFFICIAL).max():.6e}")
    print(f"dK max error: {torch.abs(dK - dK_OFFICIAL).max():.6e}")
    print(f"dV max error: {torch.abs(dV - dV_OFFICIAL).max():.6e}")
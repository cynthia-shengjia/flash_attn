import triton
import torch
import math
import triton.language as tl

from jaxtyping import Float
from torch import Tensor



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
            tl.store(pointer=pointer, value = value)
        else:
            tl.store(pointer=pointer, mask=d_mask, value = value )
    else:
        if EVEN_HEAD_DIM:
            tl.store(pointer=pointer, mask=mn_mask, value = value )
        else:
            tl.store(pointer=pointer, mask=(mn_mask & d_mask), value = value)
 

@triton.jit 
def flash_attn_fwd_kernel(
    softmax_scale,
    Q,K,V,O,LSE,
    stride_qb, stride_qm, stride_qh,
    stride_kb, stride_kn, stride_kh,
    stride_vb, stride_vn, stride_vh,
    stride_ob, stride_om, stride_oh,
    stride_lse_b, stride_lse_h,
    EVEN_M:         tl.constexpr,
    EVEN_N:         tl.constexpr,
    EVEN_HEAD_DIM:  tl.constexpr,

    seq_len_q:      tl.constexpr,
    seq_len_k:      tl.constexpr,

    head_dim:       tl.constexpr,
    nhead:          tl.constexpr,
    
    BLOCK_M:        tl.constexpr,
    BLOCK_N:        tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr,

    IS_CAUSAL:      tl.constexpr
):
    # The gird shape is (NUM_BLOCK_N, nbatch * nhead)
    start_m  = tl.program_id(0)
    off_bh   = tl.program_id(1)
    
    off_b = off_bh // nhead
    off_h = off_bh %  nhead

    offs_m = tl.arange(0,BLOCK_M)
    offs_n = tl.arange(0,BLOCK_N)
    offs_d = tl.arange(0,BLOCK_HEAD_DIM)

    q_ptr   = Q + (off_b * stride_qb) + (off_h * stride_qh) + (start_m * BLOCK_M + offs_m[:,None]) * stride_qm + offs_d[None,:]
    k_ptr   = K + (off_b * stride_kb) + (off_h * stride_kh) + (offs_n[:, None]) * stride_kn + offs_d[None, :]
    v_ptr   = V + (off_b * stride_vb) + (off_h * stride_vh) + (offs_n[:, None]) * stride_vn + offs_d[None, :]
    o_ptr   = O + (off_b * stride_ob) + (off_h * stride_oh) + (start_m * BLOCK_M + offs_m[:,None]) * stride_om + offs_d[None,:]
    lse_ptr = LSE + (off_b * stride_lse_b) + (off_h * stride_lse_h) + (start_m * BLOCK_M + offs_m)
    
    # lse_i = tl.zeros([BLOCK_M], dtype = tl.float32)
    lse_i = tl.zeros([BLOCK_M], dtype = tl.float32)
    m_i   = tl.zeros([BLOCK_M], dtype = tl.float32) - float("inf")
    l_i   = tl.zeros([BLOCK_M], dtype = tl.float32)
    o_i   = tl.zeros([BLOCK_M, BLOCK_HEAD_DIM], dtype = tl.float32)
    
    q = _load_with_dynamic_mask(
        pointer = q_ptr,
        mn_mask  = (start_m * BLOCK_M +  offs_m[:,None]) <  seq_len_q,
        d_mask  = offs_d[None,:] < head_dim,
        other = 0,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM,
        EVEN_MN = EVEN_M & EVEN_N
    )


    end_n = seq_len_k if not IS_CAUSAL else tl.minimum((start_m + 1) * BLOCK_M, seq_len_q)
    for start_n in range(0, end_n, BLOCK_N):
        
        k = _load_with_dynamic_mask(
            pointer = k_ptr + start_n * stride_kn,
            mn_mask = start_n + offs_n[:, None] < seq_len_k,
            d_mask  = offs_d[None, :] < head_dim,
            other   = 0,
            EVEN_HEAD_DIM = EVEN_HEAD_DIM,
            EVEN_MN = EVEN_M & EVEN_N,
        )    
        qk  = tl.zeros([BLOCK_M, BLOCK_N], dtype = tl.float32)
        qk += tl.dot(q, tl.trans(k))
        

        if not EVEN_N:
            qk += tl.where( (start_n + offs_n)[None,:] < seq_len_k, 0, float("-inf") )
        if IS_CAUSAL:
            qk += tl.where(  (start_m * BLOCK_M + offs_m)[:,None] >=  (start_n + offs_n)[None,:], 0, float("-inf") )
        
        # Scale the row-sum
        l_i *= tl.exp(m_i)
        o_i *= tl.exp(m_i[:,None])

        m_ij = tl.max(qk * softmax_scale, axis = -1)
        m_i  = tl.maximum(m_ij,m_i)
        P_ij = tl.exp(qk * softmax_scale - m_i[:,None])

        l_i /= tl.exp(m_i)
        l_i += tl.sum(P_ij,axis = -1)

        v = _load_with_dynamic_mask(
            pointer = v_ptr + start_n * stride_vn,
            mn_mask = start_n + offs_n[:,None] < seq_len_k,
            d_mask  = offs_d[None, :] < head_dim,
            other   = 0,
            EVEN_HEAD_DIM = EVEN_HEAD_DIM,
            EVEN_MN = EVEN_M & EVEN_N
        )

        o_ij = tl.dot(P_ij, v)
        o_i /= tl.exp(m_i[:,None])
        o_i += o_ij
    

    o_i   /= l_i[:,None]
    lse_i  = tl.log(l_i) + m_i 

    tl.store(
        pointer = lse_ptr,
        mask = offs_m + BLOCK_M * start_m < seq_len_q,
        value = lse_i
    )
    _store_with_dynamic_mask(
        pointer = o_ptr,
        d_mask  = offs_d[None,:] < head_dim,
        mn_mask = offs_m[:,None] + BLOCK_M * start_m < seq_len_q,
        value = o_i,
        EVEN_MN = EVEN_M & EVEN_N,
        EVEN_HEAD_DIM = EVEN_HEAD_DIM
    )

        

def flash_attn_fwd(
    Q: Float[Tensor, "b n h d"],
    K: Float[Tensor, "b n h d"],
    V: Float[Tensor, "b n h d"],
    is_causal = False
):
    assert Q.is_cuda and K.is_cuda and V.is_cuda
    
     
    BLOCK_M   = 32
    BLOCK_N   = 32
    # (BLOCK_M * BLOCK_DIM)
    # (BLOCK_N * BLOCK_DIM)
    
    batch_size, seq_q_len, nhead, ndim = Q.shape
    _,          seq_k_len, _,     _    = K.shape
    
    O   = torch.zeros_like(Q)
    softmax_scale = 1.0 / math.sqrt(ndim)

    seq_q_rounded = math.ceil(seq_q_len / BLOCK_M) * BLOCK_M
    LSE = torch.zeros((batch_size, nhead, seq_q_rounded), dtype = Q.dtype, device=Q.device)

    BLOCK_DIM = triton.next_power_of_2(ndim)

    grid = (
        triton.cdiv(seq_q_len, BLOCK_M),
        batch_size * nhead
    )
    flash_attn_fwd_kernel[grid](
        softmax_scale,
        Q,K,V,O,LSE,
        Q.stride(0), Q.stride(1), Q.stride(2),
        K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        O.stride(0), O.stride(1), O.stride(2),
        LSE.stride(0), LSE.stride(1),
        EVEN_M          =  (seq_q_len % BLOCK_M) == 0,
        EVEN_N          =  (seq_k_len % BLOCK_N) == 0,
        EVEN_HEAD_DIM   =  (BLOCK_DIM == ndim),

        seq_len_q       = seq_q_len,
        seq_len_k       = seq_k_len,

        head_dim        = ndim,
        nhead           = nhead,
        
        BLOCK_M         = BLOCK_M,
        BLOCK_N         = BLOCK_N,
        BLOCK_HEAD_DIM  = BLOCK_DIM,
        IS_CAUSAL       = is_causal
    )
    
    return O, LSE
    

def standard_attention(
    Q: Float[Tensor, "b n h d"],
    K: Float[Tensor, "b n h d"],
    V: Float[Tensor, "b n h d"],
    is_causal: bool = False,
) -> Float[Tensor, "b n h d"]:
    """
    标准 Attention 实现（无 scaling）
    
    Args:
        Q: Query tensor [batch, seq_len, num_heads, head_dim]
        K: Key tensor [batch, seq_len, num_heads, head_dim]
        V: Value tensor [batch, seq_len, num_heads, head_dim]
        is_causal: 是否使用 causal mask
    
    Returns:
        Output tensor [batch, seq_len, num_heads, head_dim]
    """
    batch_size, seq_len, num_heads, head_dim = Q.shape
    
    # 重排维度: [b, n, h, d] -> [b, h, n, d]
    Q = Q.transpose(1, 2)  # [b, h, n, d]
    K = K.transpose(1, 2)  # [b, h, n, d]
    V = V.transpose(1, 2)  # [b, h, n, d]
    softmax_scale = 1 /  math.sqrt(head_dim)
    
    # 计算注意力分数: Q @ K^T
    # [b, h, n, d] @ [b, h, d, n] -> [b, h, n, n]
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * softmax_scale 
    
    # 应用 causal mask（如果需要）
    if is_causal:
        # 创建下三角 mask
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=Q.device, dtype=torch.bool),
            diagonal=1
        )
        attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))
    
    # Softmax
    attn_weights = torch.softmax(attn_scores, dim=-1)
    
    rowmax = torch.max(attn_scores,dim = -1, keepdim = True).values
    # LSE = torch.log((attn_scores - rowmax).exp().sum(dim = -1) + rowmax.squeeze())
    LSE = torch.logsumexp(attn_scores,dim=-1)



    # 计算输出: attn_weights @ V
    # [b, h, n, n] @ [b, h, n, d] -> [b, h, n, d]
    output = torch.matmul(attn_weights, V)
    
    # 重排回原始维度: [b, h, n, d] -> [b, n, h, d]
    output = output.transpose(1, 2)
    
    
    
    return output,LSE
 

if __name__ == "__main__":
    batch_size, seq_q_len, nhead, ndim = 32, 128, 12, 32
    seq_k_len = 128

    Q = torch.rand((batch_size, seq_q_len,nhead,ndim)).cuda()
    K = torch.rand((batch_size, seq_q_len,nhead,ndim)).cuda()
    V = torch.rand((batch_size, seq_q_len,nhead,ndim)).cuda()
    
    O,LSE = flash_attn_fwd(
        Q,
        K,
        V,
        is_causal=True
    )
    O_OFFICIAL = torch.nn.functional.scaled_dot_product_attention(
        Q,K,V,is_causal=True
    )
    err = torch.abs(O - O_OFFICIAL).mean()
    print(err)
    O_OFFICIAL,LSE_OFFICIAL = standard_attention(
        Q,
        K,
        V,
        is_causal=True
    )

 

    err_output = torch.abs(O - O_OFFICIAL).mean()
    err_lse    = torch.abs(LSE - LSE_OFFICIAL).mean()
    print(err_output)
    print(err_lse)
    
    


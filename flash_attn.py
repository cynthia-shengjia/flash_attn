from ops.common.fused_attn_fwd import flash_attn_fwd
from ops.common.fused_attn_bwd import flash_attn_bwd


from torch import Tensor
from jaxtyping import Float
from einops import rearrange

import torch
import math


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx:torch.autograd.function.FunctionCtx,
        Q:Tensor,
        K:Tensor,
        V:Tensor,
        is_casual
    ):
        O, LSE = flash_attn_fwd(
            Q,K,V, is_causal = is_casual
        )

        ctx.save_for_backward(
            Q,K,V,O,LSE
        )

        ctx.is_causal = is_casual
        return O

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dO:  Tensor
    ):  
        Q,K,V,O,LSE = ctx.saved_tensors

        dQ,dK,dV = flash_attn_bwd(
            Q,
            K,
            V,
            O,
            dO,
            LSE,
            is_causal=ctx.is_causal
        )
        return dQ,dK,dV, None

def flash_attn(
    Q,K,V,
    is_causal = False
): 
    return FlashAttnFunc.apply(
        Q,K,V,
        is_causal
    )




def official_scaled_dot_product_attn(
    Q,K,V,is_causual
):
    
    Q = rearrange(Q, "b n h d -> b h n d")
    K = rearrange(K, "b n h d -> b h n d")
    V = rearrange(V, "b n h d -> b h n d")

    O = torch.nn.functional.scaled_dot_product_attention(
        Q,K,V,is_causal=is_causual
    )

    O = rearrange(O, "b h n d -> b n h d")
    return O
    
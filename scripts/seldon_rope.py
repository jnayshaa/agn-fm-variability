"""RoPE set-transformer encoder + preprocessor copied verbatim from SELDON v1.3.0
(https://github.com/skai-institute/seldon, TAE/models/encoders.py L42-203 and TAE/models/seldon.py
DefaultSELDONPreprocessor; BSD-3-Clause, licence reproduced below). Only change: the
`@register_module` decorators (SELDON's Hydra registry) are dropped so this file needs only torch + numpy.

BSD 3-Clause License

Copyright (c) 2025, The NSF-Simons SkAI Institute

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class RopeAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.0, temperature=5000):

        super().__init__()
        self.d_model = d_model
        self.half_dim = d_model // 2
        self.num_heads = num_heads
        self.head_dim = self.d_model // self.num_heads
        self.dropout = dropout
        self.temperature = temperature
        self.log_T = np.log(temperature)

        thetas = torch.exp(-self.log_T / self.d_model * torch.arange(0, self.d_model, 2))
        self.register_buffer("thetas", thetas)

        self.qkv_ = nn.Linear(d_model, 3*d_model)

    def get_terms(self, t):

        with torch.no_grad():
            cos_terms = torch.zeros((*t.shape, self.d_model), device=t.device) # B x S x d_model
            cos_terms[:, :, ::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            cos_terms[:, :, 1::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

            sin_terms = torch.zeros((*t.shape, self.d_model), device=t.device)
            sin_terms[:, :, ::2] = -torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            sin_terms[:, :, 1::2] = torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

        return cos_terms, sin_terms

    #@torch.compiler.disable
    def apply_terms(self, x, cos_terms, sin_terms):

        *lead, e = x.shape
        x1, x2 = x.reshape(*lead, self.half_dim, 2).unbind(-1)
        x_flipped = torch.stack([x2, x1], dim=-1)
        return x_flipped.reshape(*lead, e) * sin_terms.reshape(*lead, e) + x*cos_terms.reshape(*lead, e)


    def get_R_theta(self, t):
        # For the efficient implimentation:
        # a = torch.arange(8)
        # (torch.flip(a.reshape(4,2), dims=(-1,))*torch.tensor([[-1.0, 1.0]]).reshape(-1)
        # Or use the sin vector for the sign
        # Gives the sin component


        with torch.no_grad():
            cos_terms = torch.zeros((*t.shape, self.d_model), device=t.device) # B x S x d_model
            cos_terms[:, :, ::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            cos_terms[:, :, 1::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

            minus_sin_terms = torch.zeros((*t.shape, self.d_model), device=t.device)
            sin_terms = torch.zeros((*t.shape, self.d_model), device=t.device)

            minus_sin_terms[:, :, ::2] = -torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            sin_terms[:, :, 1::2] = torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

            R = torch.diag_embed(cos_terms) + torch.diag_embed(sin_terms[:, :, 1:], offset=-1) + torch.diag_embed(minus_sin_terms[:, :, :-1], offset=1)
            # B x S x E x E
        
        return R

    def qkv(self, x, t):

        b, s, e = x.shape
        #R = self.get_R_theta(t).reshape(b*s, e, e) # (B x S) x E x E
        q, k, v = self.qkv_(x.reshape(b*s, e)).chunk(3, dim=-1) # 3 (B x S) x E

        cos_terms, sin_terms = self.get_terms(t)
        q_r = self.apply_terms(q, cos_terms, sin_terms)
        k_r = self.apply_terms(k, cos_terms, sin_terms)

        #q_r, k_r = torch.bmm(R, torch.stack([q, k], dim=-1)).unbind(-1) # 2 (B x S) x E
        return torch.stack([q_r, k_r, v], dim=-1).reshape(b, s, 3*e)

    def forward(self, x, t, mask=None, *args, **kwargs):
        # x: B x S x E
        # t: B x S
        # mask: B x S

        b, s, e = x.shape

        q, k, v = (
            self.qkv(x, t)
            .reshape(
                b,
                s,
                3,
                self.num_heads,
                self.head_dim,
            )
            .permute(2, 0, 3, 1, 4) # B x H x S x dH
        ).unbind(0)

        with torch.no_grad():
            #attn_mask = torch.zeros((b, s, s), dtype=x.dtype, device=x.device)
            #attn_mask.masked_fill_((mask[:, None, :] & mask[:, :, None]).logical_not(), float("-inf"))
            #attn_mask = attn_mask.reshape(b, 1, s, s) # B x H x S x S
            attn_mask = torch.zeros((b, 1, 1, s), dtype=x.dtype, device=x.device)
            attn_mask.masked_fill_(mask[:, None, None, :].logical_not(), float("-inf"))
            attn_mask = attn_mask.expand(b, 1, s, s)

        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0).transpose(1, 2).reshape(b, s, e)


class RopeTransformerBlock(nn.Module):


    def __init__(self, d_model, dim_feedforward, num_heads=1, dropout=0.0, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

        self.attention = RopeAttention(d_model=d_model, num_heads=num_heads, dropout=dropout, **kwargs)
        

    def forward(self, x, t, mask, args=None):

        x1 = self.attention(self.norm1(x), t, mask) + x
        x2 = self.ff(x1) + x1
        return x2

class RopeSetTransformer(nn.Module):


    def __init__(self, d_model, dim_feedforward, num_layers, num_heads=1, dropout=0.0, **kwargs):
        super().__init__()
        self.num_layers = num_layers
        self.ode_solver = None
        self.hidden_size = d_model
        self.transformer_layers = nn.ModuleList(
            [
                RopeTransformerBlock(d_model, dim_feedforward, num_heads, dropout, **kwargs)
            for _ in range(num_layers)]
        )
        #self.compile(mode='max-autotune')

    def rnn(*args, **kwargs):

        return self(*args, **kwargs)

    def forward(self, x, t, mask, args=None):

        x = x * mask[:, :, None]
        t = t * mask
        for layer in self.transformer_layers:
            x = layer(x, t, mask)
        return x, torch.sum(x * mask[:, :, None], dim=-2)/torch.sum(mask[:, :, None], dim=-2).clamp_min(1.0)



class DefaultSELDONPreprocessor:
    # Think: Could adding a train/val mode to this class
    # Allow faster augmentation post-collation?

    def __init__(self, zero_point=1.0, time_scale=1.0):

        self.zero_point = zero_point
        self.time_scale = time_scale
        self.log10 = math.log(10)

    def preprocess(self, time=None, flux=None, flux_error=None, band_idx=None, detection_flag=None):
        # WARNING: This is order-dependent

        outputs = []
        if time is not None:
            scaled_time = time / self.time_scale
            outputs.append(scaled_time)
        if flux is not None:
            flux_normed = torch.sign(flux / self.zero_point) * torch.log10(1 + torch.abs(flux / self.zero_point)) 
            outputs.append(flux_normed)
        if flux_error is not None:
            flux_error_normed = flux_error / (torch.abs(flux / self.zero_point) + 1) / self.log10 / self.zero_point
            outputs.append(flux_error_normed)
        if band_idx is not None:
            outputs.append(band_idx)
        if detection_flag is not None:
            outputs.append(detection_flag)

        return outputs

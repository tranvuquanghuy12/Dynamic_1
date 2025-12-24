
import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, repeat

class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=12, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim if context_dim is not None else query_dim
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None):
        h = self.heads
        q = self.to_q(x)
        context = context if context is not None else x
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        
        # <<< FIX QUAN TRỌNG: Gộp các heads lại trước khi đưa vào to_out >>>
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)

class PerceiverResampler(nn.Module):
    def __init__(self, dim, depth=4, heads=12, dim_head=64, num_latents=16):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head),
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim * 4),
                    nn.GELU(),
                    nn.Linear(dim * 4, dim)
                )
            ]))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        b = x.shape[0]
        latents = repeat(self.latents, 'n d -> b n d', b=b)
        for attn, ff in self.layers:
            latents = attn(latents, x) + latents
            latents = ff(latents) + latents
        return self.norm(latents)

class ProjPlusModel(nn.Module):
    def __init__(self, cross_attention_dim=768, id_embeddings_dim=512, num_tokens=16):
        super().__init__()
        self.input_adapter = nn.Linear(id_embeddings_dim, cross_attention_dim)
        self.perceiver_resampler = PerceiverResampler(dim=cross_attention_dim, num_latents=num_tokens)

    def forward(self, id_embeds):
        # id_embeds: [B, 512]
        if id_embeds.ndim == 2:
            id_embeds = id_embeds.unsqueeze(1)
        
        x = self.input_adapter(id_embeds)
        # x: [B, 1, 768]
        tokens = self.perceiver_resampler(x)
        # tokens: [B, 16, 768]
        return tokens

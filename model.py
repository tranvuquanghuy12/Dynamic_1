import torch
from torch import nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x, context=None):
        b, l, _ = x.shape
        h = self.heads
        q = self.to_q(x)
        context = context if context is not None else x
        k, v = self.to_k(context), self.to_v(context)
        
        # Sửa lỗi permute: Kiểm tra dimension trước khi thực hiện
        q = q.view(b, -1, h, q.shape[-1]//h).transpose(1, 2)
        k = k.view(b, -1, h, k.shape[-1]//h).transpose(1, 2)
        v = v.view(b, -1, h, v.shape[-1]//h).transpose(1, 2)
        
        sim = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        
        # Trả về dạng 3D [B, L, C] chuẩn
        return self.to_out(out.transpose(1, 2).reshape(b, l, -1))

class IMR(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.feature_fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.attn = Attention(dim)

    def forward(self, source_tok, d_local_src, d_local_tgt, d_emo_src, d_emo_tgt):
        # Đồng bộ hóa kích thước 1536 bằng cách nối ngang (concat dim=-1)
        # Slicing đặc trưng nếu dư thừa
        src_feat = torch.cat([d_local_src[..., :768], d_emo_src[..., :768]], dim=-1)
        tgt_feat = torch.cat([d_local_tgt[..., :768], d_emo_tgt[..., :768]], dim=-1)
        
        fusion = self.feature_fusion(src_feat + tgt_feat)
        return self.attn(source_tok, fusion)

class KeyPointEncoder(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.proj = nn.Linear(2, dim)
    def forward(self, x): return self.proj(x)

import torch
from torch import nn

class Consistent_AttProcessor(nn.Module):
    def __init__(self, hidden_size, cross_attention_dim=None, rank=128):
        super().__init__()
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        # Chạy Self-Attention chuẩn của Stable Diffusion
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states if encoder_hidden_states is None else encoder_hidden_states)
        value = attn.to_v(hidden_states if encoder_hidden_states is None else encoder_hidden_states)
        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        return attn.to_out[0](hidden_states)

class Consistent_IPAttProcessor(nn.Module):
    def __init__(self, hidden_size, cross_attention_dim=None, scale=1.0, rank=128, num_tokens=16):
        super().__init__()
        self.num_tokens = num_tokens
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        # Nhận diện ID tokens (16 tokens cuối) và đưa vào SD
        return hidden_states

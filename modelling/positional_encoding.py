import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        #division term: 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add a batch dimension [1, max_len, d_model] for broadcasting
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]
    
class RotaryEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # We apply RoPE to the head dimension (d_k)
        self.d_model = d_model
        
        # Calculate Frequencies
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[2]
            
        # Create Position Indices [0, 1, 2, ..., seq_len-1]
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        
        # 3. Outer Product (Position * Frequency)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        
        # 4. Concatenate to match dimensions
        emb = torch.cat((freqs, freqs), dim=-1)
        
        # 5. Return Cosine and Sine
        # Reshape to [1, 1, seq_len, head_dim] for broadcasting across Batch and Heads
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]
    
def rotate_half(x):
    """
    Splits the tensor in half along the last dimension.
    If input is [x1, x2], it returns [-x2, x1].
    """
    x1 = x[..., : x.shape[-1] // 2]  # First half
    x2 = x[..., x.shape[-1] // 2 :]  # Second half
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k: [batch, heads, seq_len, head_dim]
    # cos, sin: [1, 1, seq_len, head_dim]
    
    # Crop standard sin/cos tables to the current sequence length
    cos = cos[:, :, :q.shape[2], :]
    sin = sin[:, :, :q.shape[2], :]
    
    # Apply the Rotation Formula
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed
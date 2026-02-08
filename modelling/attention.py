import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .positional_encoding import RotaryEmbedding, apply_rotary_pos_emb, rotate_half

class Attention(nn.Module):

    def __init__(self, mask_future=False):
        super(Attention, self).__init__()
        self.mask_future = mask_future

    def forward(self, q, k, v, mask=None):
        # scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (k.size(-1) ** 0.5)

        # Apply attention mask (for padding)
        if mask is not None:
            # Expand mask to cover all query positions
            # mask shape: (batch_size, seq_len_k) -> (batch_size, seq_len_q, seq_len_k)
            expanded_mask = mask.unsqueeze(1).expand(-1, q.size(1), -1)
            attn_scores = attn_scores.masked_fill(expanded_mask == 0, float('-inf'))
        
        # Apply causal mask (for future masking)
        if self.mask_future:
            seq_len = q.size(1)
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=q.device))
            attn_scores = attn_scores.masked_fill(causal_mask == 0, float('-inf'))
        
        attn_probs = F.softmax(attn_scores, dim=-1)

        # attention output
        out = torch.matmul(attn_probs, v)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, mask_future=False, rope=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.mask_future = mask_future
        self.rope = rope

        if self.rope:
            self.rotary_embedding = RotaryEmbedding(self.d_k)
        
        # Linear Projections
        self.query_transform = nn.Linear(d_model, d_model, bias=False)
        self.key_transform = nn.Linear(d_model, d_model, bias=False)
        self.value_transform = nn.Linear(d_model, d_model, bias=False)
        self.output_transform = nn.Linear(d_model, d_model, bias=False)
        
    def forward(self, query, key, value, mask=None):
        # query, key, value shape: [batch_size, seq_len, d_model]
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)
        
        # 1. Linear Projections
        Q = self.query_transform(query) 
        K = self.key_transform(key)
        V = self.value_transform(value)
        
        # 2. Reshape and Transpose for Multi-Head
        # [batch, seq_len, num_heads, d_k] -> [batch, num_heads, seq_len, d_k]
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        if self.rope:
            cos, sin = self.rotary_embedding(Q, seq_len=Q.size(2))
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
        
        # 3. Scaled Dot Product Attention
        # Shape: [batch, num_heads, seq_len_q, seq_len_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 4. Apply Masks
        # Padding Mask
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)
            # Fill where mask is 0 (padding) with -infinity
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Future (Causal) Mask
        if self.mask_future:
            causal_mask = torch.triu(torch.ones((seq_len_q, seq_len_k), device=scores.device), diagonal=1).bool()
            scores = scores.masked_fill(causal_mask, -1e9)
        
        # 5. Softmax and Weighted Sum
        attn_probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_probs, V)
        
        # 6. Concatenate and Output
        # [batch, num_heads, seq_len_q, d_k] -> [batch, seq_len_q, num_heads, d_k] -> [batch, seq_len_q, d_model]
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.output_transform(context)
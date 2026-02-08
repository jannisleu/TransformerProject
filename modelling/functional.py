import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .positional_encoding import PositionalEncoding

import torch
import torch.nn as nn

class FeatureTransformation(nn.Module):
    def __init__(self, input_dim, feature_dim, dropout):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, feature_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(feature_dim, input_dim)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class BaseTransformerLayer(nn.Module):
    def __init__(self, input_dim, num_heads, feature_dim, dropout=0.0, rope=False):
        super().__init__()
        
        # 1. Self-Attention
        self.self_attention = MultiHeadAttention(d_model=input_dim, num_heads=num_heads, rope=rope)
        self.dropout1 = nn.Dropout(dropout)
        self.layer_norm_1 = nn.LayerNorm(input_dim)
        
        # 2. Feed Forward
        self.feature_transformation = FeatureTransformation(input_dim, feature_dim, dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.layer_norm_2 = nn.LayerNorm(input_dim)

    def forward(self, x, attention_mask=None):
        # Sublayer 1: Self-Attention
        attn_out = self.self_attention(x, x, x, mask=attention_mask)
        x = self.layer_norm_1(x + self.dropout1(attn_out))
        
        # Sublayer 2: Feed Forward
        ffn_out = self.feature_transformation(x)
        x = self.layer_norm_2(x + self.dropout2(ffn_out))
        
        return x
    
class TransformerDecoderLayer(nn.Module):
    def __init__(self, input_dim, num_heads, feature_dim, dropout=0.0, rope=False):
        super().__init__()
        
        # 1. Masked Multi-Head Self-Attention
        self.self_attention = MultiHeadAttention(d_model=input_dim, num_heads=num_heads, mask_future=True, rope=rope)
        self.dropout1 = nn.Dropout(dropout)
        self.layer_norm_1 = nn.LayerNorm(input_dim)
        
        # 2. Encoder-Decoder Cross-Attention
        self.encoder_attention = MultiHeadAttention(d_model=input_dim, num_heads=num_heads, mask_future=False, rope=False)
        self.dropout2 = nn.Dropout(dropout)
        self.layer_norm_2 = nn.LayerNorm(input_dim)
        
        # 3. Position-wise Feed Forward
        self.feature_transformation = FeatureTransformation(input_dim, feature_dim, dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.layer_norm_3 = nn.LayerNorm(input_dim)

    def forward(self, x, encoder_output, encoder_mask=None, attention_mask=None):
        """
        Args:
            x: Decoder input (Batch, Seq_Len, Dim)
            encoder_output: Encoder hidden states (Batch, Seq_Len_Enc, Dim)
            encoder_mask: Mask for encoder outputs (Batch, Seq_Len_Enc)
            attention_mask: Mask for decoder inputs (Batch, Seq_Len)
        """
        
        # Masked Self-Attention
        attn_out = self.self_attention(x, x, x, mask=attention_mask)
        x = self.layer_norm_1(x + self.dropout1(attn_out))
        
        # Encoder-Decoder Cross-Attention
        # Query comes from Decoder (x)
        # Key and Value come from Encoder (encoder_output)
        # We use encoder_mask here to avoid attending to encoder padding
        cross_attn_out = self.encoder_attention(
            query=x, 
            key=encoder_output, 
            value=encoder_output, 
            mask=encoder_mask
        )
        x = self.layer_norm_2(x + self.dropout2(cross_attn_out))
        
        # --- Sublayer 3: Feed Forward ---
        ffn_out = self.feature_transformation(x)
        x = self.layer_norm_3(x + self.dropout3(ffn_out))
        
        return x

class Transformer(nn.Module):
    def __init__(
        self, 
        vocab_size, 
        d_model, 
        n_heads, 
        num_encoder_layers, 
        num_decoder_layers, 
        dim_feedforward, 
        dropout=0.1, 
        max_len=5000,
        rope=False
    ):
        super().__init__()
        
        # 1. Embeddings and Positional Encoding
        self.embedding = nn.Embedding(vocab_size, d_model)
        if not rope:
            self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        
        # 2. Encoder Stack
        self.encoder_layers = nn.ModuleList([
            BaseTransformerLayer(d_model, n_heads, dim_feedforward, dropout, rope)
            for _ in range(num_encoder_layers)
        ])
        
        # 3. Decoder Stack
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, n_heads, dim_feedforward, dropout, rope)
            for _ in range(num_decoder_layers)
        ])
        
        # 4. Final Projection
        self.projection = nn.Linear(d_model, vocab_size)
        
        # 5. Parameter Sharing (Weight Tying)
        self.projection.weight = self.embedding.weight
        
        self.d_model = d_model
        self.rope = rope

    def encode(self, src, src_mask=None):
        # Embed and Add Position Encoding
        # Scale embedding by sqrt(d_model) as per paper
        x = self.embedding(src) * (self.d_model ** 0.5)
        if not self.rope:
            x = self.pos_encoder(x)
        x = self.dropout(x)
        
        # Pass through Encoder Layers
        for layer in self.encoder_layers:
            x = layer(x, attention_mask=src_mask)
            
        return x

    def decode(self, tgt, memory, tgt_mask=None, memory_mask=None):
        # Embed and Add Position Encoding
        x = self.embedding(tgt) * (self.d_model ** 0.5)
        if not self.rope:
            x = self.pos_encoder(x)
        x = self.dropout(x)
        
        # Pass through Decoder Layers
        for layer in self.decoder_layers:
            x = layer(
                x, 
                encoder_output=memory, 
                encoder_mask=memory_mask, 
                attention_mask=tgt_mask,
            )
            
        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        src: Source sequence indices [Batch, Src_Len]
        tgt: Target sequence indices [Batch, Tgt_Len]
        src_mask: Mask for source padding [Batch, Src_Len]
        tgt_mask: Mask for target padding/causality [Batch, Tgt_Len]
        """
        
        # 1. Encode
        memory = self.encode(src, src_mask)
        
        # 2. Decode
        output = self.decode(tgt, memory, tgt_mask=tgt_mask, memory_mask=src_mask)
        
        # 3. Project to Vocab
        logits = self.projection(output)
        
        return logits
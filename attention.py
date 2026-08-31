import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads ==0, "d_out is indivisible by num_heads"
        
        self.num_heads = num_heads  
        self.head_dim= d_out//num_heads
        self.d_out = d_out
        
        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.proj = nn.Linear(d_out, d_out)
        self.dropout=dropout
        
    def forward (self, x):
        batch_size, num_tokens, embed_dim = x.shape
            
        qkv = self.qkv(x)
            
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
            
        qkv = qkv.permute(2, 0, 3, 1, 4)
            
        queries, keys, values = qkv
            
        use_dropout = 0. if not self.training else self.dropout
            
        context_vec = nn.functional.scaled_dot_product_attention(queries, keys, values, attn_mask=None, dropout_p=use_dropout,is_causal=True)
            
        context_vec= context_vec.transpose(1,2).contiguous().view(batch_size, num_tokens, self.d_out)
            
        context_vec = self.proj(context_vec)
            
        return context_vec    
                
                    
"""
The "trick" behind self-attention, built up in 4 versions (video: 00:42 -> 01:11).
All four versions compute: for every position t, a weighted average of tokens 0..t.
Run:  python attention_walkthrough.py
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)
B, T, C = 4, 8, 2                       # batch, time (context), channels
x = torch.randn(B, T, C)

# Version 1: explicit for-loops (slow, but the clearest definition)
xbow = torch.zeros(B, T, C)
for b in range(B):
    for t in range(T):
        xbow[b, t] = x[b, : t + 1].mean(0)

# Version 2: matrix multiply with a lower-triangular matrix
wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
xbow2 = wei @ x                         # (T,T) @ (B,T,C) -> (B,T,C)

# Version 3: softmax over a masked matrix (the form attention will use)
tril = torch.tril(torch.ones(T, T))
wei = torch.zeros(T, T).masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x

# Version 4: self-attention -- weights are now DATA DEPENDENT
head_size = 16
key, query, value = (nn.Linear(C, head_size, bias=False) for _ in range(3))
k, q, v = key(x), query(x), value(x)    # (B,T,head_size)
wei = q @ k.transpose(-2, -1) * head_size ** -0.5   # (B,T,T), scaled
wei = wei.masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
out = wei @ v                           # (B,T,head_size)

print("v1 == v2 :", torch.allclose(xbow, xbow2, atol=1e-6))
print("v1 == v3 :", torch.allclose(xbow, xbow3, atol=1e-6))
print("v4 output shape:", tuple(out.shape))
print("attention row for last token (sums to 1, zeros on future):\n", wei[0, -1])

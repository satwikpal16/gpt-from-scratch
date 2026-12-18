"""Baseline from the video (00:22): bigram language model. Each token only looks at itself."""
import torch, torch.nn as nn
from torch.nn import functional as F


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits[:, -1], -1), 1)], dim=1)
        return idx

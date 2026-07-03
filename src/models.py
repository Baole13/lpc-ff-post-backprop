import torch
import torch.nn as nn
import torch.nn.functional as F


def get_context_token(x, benchmark="one-token"):
    if benchmark == "one-token":
        return x[:, -1]
    if benchmark == "two-token":
        return (2 * x[:, -1] + 3 * x[:, -2]) % 128
    raise ValueError(f"Unknown benchmark: {benchmark}")


class BackpropContextModel(nn.Module):
    def __init__(self, vocab_size, dim, hidden_dim, num_blocks, benchmark="one-token"):
        super().__init__()
        self.benchmark = benchmark
        self.emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, dim),
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, x):
        context = get_context_token(x, self.benchmark)
        h = self.emb(context)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


class LocalFFBlock(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, h):
        return h + self.net(h)

    def goodness(self, h):
        return (h**2).mean(dim=-1)

    def ff_loss(self, h_pos, h_neg, threshold=2.0):
        g_pos = self.goodness(h_pos)
        g_neg = self.goodness(h_neg)
        return F.softplus(threshold - g_pos).mean() + F.softplus(g_neg - threshold).mean()


class LPCFFModel(nn.Module):
    def __init__(self, vocab_size, dim, hidden_dim, num_blocks):
        super().__init__()
        self.x_emb = nn.Embedding(vocab_size, dim)
        self.y_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([LocalFFBlock(dim, hidden_dim) for _ in range(num_blocks)])

    def pair_embedding(self, x_context, y_candidate):
        return self.x_emb(x_context) + self.y_emb(y_candidate)

    def forward_until(self, h, block_idx):
        with torch.no_grad():
            for i in range(block_idx):
                h = self.blocks[i](h).detach()
        return h

    def score(self, x_context, y_candidate):
        h = self.pair_embedding(x_context, y_candidate)
        for block in self.blocks:
            h = block(h)
        return (h**2).mean(dim=-1)


class ByteContextEncoder(nn.Module):
    def __init__(self, vocab_size, seq_len, dim, hidden_dim):
        super().__init__()
        self.seq_len = seq_len
        self.byte_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(seq_len, dim)
        self.proj = nn.Sequential(
            nn.LayerNorm(seq_len * dim),
            nn.Linear(seq_len * dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        positions = torch.arange(self.seq_len, device=x.device)
        h = self.byte_emb(x) + self.pos_emb(positions)[None, :, :]
        h = h.reshape(x.size(0), self.seq_len * h.size(-1))
        return self.proj(h)


class BackpropByteContextModel(nn.Module):
    def __init__(self, vocab_size, seq_len, dim, hidden_dim, num_blocks, context_hidden_dim):
        super().__init__()
        self.context_encoder = ByteContextEncoder(vocab_size, seq_len, dim, context_hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, dim),
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, x):
        h = self.context_encoder(x)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


class PublicCorpusLPCFFModel(nn.Module):
    def __init__(self, vocab_size, seq_len, dim, hidden_dim, num_blocks, context_hidden_dim):
        super().__init__()
        self.context_encoder = ByteContextEncoder(vocab_size, seq_len, dim, context_hidden_dim)
        self.y_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([LocalFFBlock(dim, hidden_dim) for _ in range(num_blocks)])

    def encode_context(self, x_window):
        return self.context_encoder(x_window)

    def pair_embedding(self, context_repr, y_candidate):
        return context_repr + self.y_emb(y_candidate)

    def forward_until(self, h, block_idx):
        with torch.no_grad():
            for i in range(block_idx):
                h = self.blocks[i](h).detach()
        return h

    def score_context_candidates(self, context_repr, y_candidates):
        h = self.pair_embedding(context_repr, y_candidates)
        for block in self.blocks:
            h = block(h)
        return (h**2).mean(dim=-1)

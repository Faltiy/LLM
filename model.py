"""The GPT from gpt-v1.ipynb, with its settings in a GPTConfig instead of in global variables."""

from dataclasses import dataclass
from os import PathLike
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    """The settings needed to build the same model again; saved next to the weights."""

    vocab_size: int
    block_size: int = 64
    n_embd: int = 384
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.2
    pre_norm: bool = False
    learned_positions: bool = True
    final_norm: bool = True

    def __post_init__(self) -> None:
        for name in ('vocab_size', 'block_size', 'n_embd', 'n_head', 'n_layer'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be at least 1, not {getattr(self, name)}')
        if self.n_embd % self.n_head != 0:
            raise ValueError(f'n_embd ({self.n_embd}) must divide evenly by n_head ({self.n_head})')
        if not self.learned_positions and self.n_embd % 2 != 0:
            raise ValueError(f'n_embd ({self.n_embd}) must be even for sinusoidal positions')

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head


class Head(nn.Module):
    """One head of scaled dot-product attention with a causal mask."""

    tril: torch.Tensor

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.key = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.query = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.value = nn.Linear(config.n_embd, config.head_size, bias=False)
        # Always the same for a block_size, so it isn't saved with the weights
        mask = torch.ones(config.block_size, config.block_size, dtype=torch.bool).tril()
        self.register_buffer('tril', mask, persistent=False)
        self.dropout = nn.Dropout(config.dropout)
        self.keep_wei = False  # True makes forward save its weights in last_wei, for the heatmaps
        self.last_wei: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        k = self.key(x)  # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(~self.tril[:T, :T], float('-inf'))
        wei = F.softmax(wei, dim=-1)
        if self.keep_wei:
            self.last_wei = wei.detach()
        wei = self.dropout(wei)

        v = self.value(x)  # (B, T, head_size)
        return wei @ v  # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Several attention heads side by side, joined and mixed by a linear layer."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        return self.dropout(self.proj(out))  # (B, T, n_embd)


class FeedForward(nn.Module):
    """Two linear layers with a ReLU between them, applied to each position separately."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """One decoder layer: self-attention, then feed-forward."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.pre_norm = config.pre_norm
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            x = x + self.sa(self.ln1(x))  # (B, T, n_embd)
            x = x + self.ffwd(self.ln2(x))  # (B, T, n_embd)
        else:
            x = self.ln1(x + self.sa(x))  # (B, T, n_embd)
            x = self.ln2(x + self.ffwd(x))  # (B, T, n_embd)
        return x


class SinusoidalPositions(nn.Module):
    """Fixed sine and cosine position vectors; called like nn.Embedding, but with nothing to learn."""

    encoding: torch.Tensor

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        position = torch.arange(config.block_size).unsqueeze(1)  # (block_size, 1)
        divisor = 10000 ** (torch.arange(0, config.n_embd, 2) / config.n_embd)  # (n_embd / 2)
        encoding = torch.zeros(config.block_size, config.n_embd)
        encoding[:, 0::2] = torch.sin(position / divisor)  # even features
        encoding[:, 1::2] = torch.cos(position / divisor)  # odd features
        self.register_buffer('encoding', encoding, persistent=False)  # like tril, not saved

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.encoding[positions]


class GPTLanguageModel(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table: nn.Module
        if config.learned_positions:
            self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        else:
            self.position_embedding_table = SinusoidalPositions(config)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        # Identity returns its input unchanged
        self.ln_f = nn.LayerNorm(config.n_embd) if config.final_norm else nn.Identity()
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)  # runs on every layer, including those inside the blocks

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, index: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the scores, always (B, T, vocab_size), and the loss, or None without targets."""
        T = index.shape[1]
        if T > self.config.block_size:
            raise ValueError(f'the model takes at most {self.config.block_size} characters, not {T}')

        tok_emb = self.token_embedding_table(index)  # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=index.device))  # (T, n_embd)
        x = tok_emb + pos_emb  # (B, T, n_embd): the same positions are added to every block
        x = self.blocks(x)  # (B, T, n_embd)
        x = self.ln_f(x)  # (B, T, n_embd)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())  # one row per prediction
        return logits, loss

    @torch.no_grad()
    def generate(
        self, index: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None
    ) -> torch.Tensor:
        """Add max_new_tokens characters to index. top_k=None allows every character.

        Call model.eval() first, or dropout changes the text.
        """
        if index.shape[1] == 0:
            raise ValueError('index needs at least one character to start from')
        if temperature <= 0:
            raise ValueError(f'temperature must be above 0, not {temperature}')
        if top_k is not None and top_k < 1:
            raise ValueError(f'top_k must be at least 1, not {top_k}')

        for _ in range(max_new_tokens):
            index_cond = index[:, -self.config.block_size :]  # the most the model takes
            logits, _ = self(index_cond)
            logits = logits[:, -1, :] / temperature  # last time step only: (B, C)
            if top_k is not None:
                top, _ = torch.topk(logits, min(top_k, logits.shape[-1]))  # largest first: (B, top_k)
                logits = logits.masked_fill(logits < top[:, [-1]], float('-inf'))  # below the smallest one kept
            probs = F.softmax(logits, dim=-1)
            next_index = torch.multinomial(probs, num_samples=1)  # (B, 1)
            index = torch.cat((index, next_index), dim=1)  # (B, T + 1)
        return index


def load_model(
    path: str | PathLike[str], device: torch.device | str = 'cpu'
) -> tuple[GPTLanguageModel, dict[str, Any]]:
    """Build the model saved in path; return it with everything the file holds.

    Files from before model.py existed work too. They also hold the masks, which the model now
    makes itself, and leave out the settings that didn't exist yet.
    """
    saved = torch.load(path, map_location=device, weights_only=True)
    model = GPTLanguageModel(GPTConfig(**{'vocab_size': len(saved['chars']), **saved['config']}))
    model.load_state_dict({k: v for k, v in saved['model'].items() if not k.endswith(('.tril', '.encoding'))})
    return model.to(device), saved

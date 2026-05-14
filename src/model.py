"""SMILES-VAE: GRU encoder-decoder, character-level."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAEConfig:
    """Model boyutları (config dosyasında saklanır)."""
    vocab_size: int
    emb_dim: int = 128
    hidden_dim: int = 256
    latent_dim: int = 64
    max_len: int = 64
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "VAEConfig":
        return cls(**d)


class SmilesVAE(nn.Module):
    """Tek katmanlı GRU encoder + tek katmanlı GRU decoder.

    Decoder, latent z'den hidden init'i çıkarır ve teacher forcing ile token-by-token üretir.
    """

    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg

        # Paylaşılan embedding (encoder + decoder)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=cfg.pad_id)

        # Encoder
        self.enc_gru = nn.GRU(cfg.emb_dim, cfg.hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.fc_logvar = nn.Linear(cfg.hidden_dim, cfg.latent_dim)

        # Latent -> decoder hidden
        self.fc_latent_to_hidden = nn.Linear(cfg.latent_dim, cfg.hidden_dim)

        # Decoder: input = embed(token) || z (her adımda z'yi tekrar besle)
        self.dec_gru = nn.GRU(cfg.emb_dim + cfg.latent_dim, cfg.hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    # --------- encode / decode parçaları ---------
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(x)
        _, h = self.enc_gru(emb)        # h: (1, B, H)
        h = h.squeeze(0)                 # (B, H)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_train(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: girdi olarak gerçek hedef tokenleri kullan."""
        B, T = x.size()
        h0 = torch.tanh(self.fc_latent_to_hidden(z)).unsqueeze(0)  # (1, B, H)
        emb = self.embed(x)                                        # (B, T, E)
        z_expand = z.unsqueeze(1).expand(B, T, z.size(-1))         # (B, T, Z)
        dec_in = torch.cat([emb, z_expand], dim=-1)                # (B, T, E+Z)
        out, _ = self.dec_gru(dec_in, h0)                          # (B, T, H)
        logits = self.fc_out(out)                                  # (B, T, V)
        return logits

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        # Decoder girdisi: x[:, :-1], hedef: x[:, 1:]   (kayma)
        dec_input = x[:, :-1]
        logits = self.decode_train(z, dec_input)
        return logits, mu, logvar

    # --------- sampling ---------
    @torch.no_grad()
    def sample(
        self,
        n: int,
        max_len: Optional[int] = None,
        temperature: float = 1.0,
        device: Optional[torch.device] = None,
        z: Optional[torch.Tensor] = None,
    ) -> List[List[int]]:
        """N(0, I)'den z örnekle, otoregresif decode et. Token id listesi döner."""
        self.eval()
        cfg = self.cfg
        device = device or next(self.parameters()).device
        L = max_len or cfg.max_len
        if z is None:
            z = torch.randn(n, cfg.latent_dim, device=device)
        else:
            z = z.to(device)
            n = z.size(0)

        h = torch.tanh(self.fc_latent_to_hidden(z)).unsqueeze(0)   # (1, n, H)
        cur = torch.full((n, 1), cfg.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(n, dtype=torch.bool, device=device)
        outputs: List[List[int]] = [[] for _ in range(n)]

        for _ in range(L):
            emb = self.embed(cur)                                  # (n, 1, E)
            zt = z.unsqueeze(1)                                    # (n, 1, Z)
            dec_in = torch.cat([emb, zt], dim=-1)
            out, h = self.dec_gru(dec_in, h)                       # (n, 1, H)
            logits = self.fc_out(out[:, -1, :]) / max(temperature, 1e-6)
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)     # (n, 1)
            for i in range(n):
                if finished[i]:
                    continue
                t = int(next_tok[i, 0].item())
                if t == cfg.eos_id:
                    finished[i] = True
                    continue
                outputs[i].append(t)
            cur = next_tok
            if bool(finished.all()):
                break
        return outputs

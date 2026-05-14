"""Eğitilmiş checkpoint'ten örnekleme."""
from __future__ import annotations

import os
from typing import List, Tuple

import torch

from .data import SmilesTokenizer
from .model import SmilesVAE, VAEConfig


def load_model(
    ckpt_path: str, tokenizer_path: str | None = None, device: torch.device | None = None
) -> Tuple[SmilesVAE, SmilesTokenizer, dict]:
    """Checkpoint + tokenizer yükle, eval moduna al."""
    device = device or torch.device("cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = VAEConfig.from_dict(payload["config"])
    model = SmilesVAE(cfg).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    if tokenizer_path is None:
        tokenizer_path = os.path.join(os.path.dirname(ckpt_path), "tokenizer.json")
    tok = SmilesTokenizer.load(tokenizer_path)
    return model, tok, payload


def sample_smiles(
    model: SmilesVAE,
    tok: SmilesTokenizer,
    n: int,
    temperature: float = 1.0,
    device: torch.device | None = None,
    batch_size: int = 256,
) -> List[str]:
    """N adet ham SMILES üret (geçersizler dahil); küçük partiler hâlinde."""
    out: List[str] = []
    remaining = n
    while remaining > 0:
        b = min(batch_size, remaining)
        ids_list = model.sample(b, temperature=temperature, device=device)
        for ids in ids_list:
            out.append(tok.decode(ids))
        remaining -= b
    return out

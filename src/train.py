"""VAE eğitim döngüsü: CE + β·KL, β annealing, teacher forcing."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import SmilesVAE


@dataclass
class TrainConfig:
    epochs: int = 12
    batch_size: int = 128
    lr: float = 1e-3
    grad_clip: float = 1.0
    beta_max: float = 1.0
    beta_warmup_frac: float = 0.5  # toplam adımın ilk yarısında 0->beta_max
    log_every: int = 50


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Standart Normal'a karşı KL (eleman başına ortalama)."""
    return -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def reconstruction_loss(
    logits: torch.Tensor, target: torch.Tensor, pad_id: int
) -> torch.Tensor:
    """Cross-entropy, pad token'larını yoksay."""
    V = logits.size(-1)
    return F.cross_entropy(
        logits.reshape(-1, V), target.reshape(-1), ignore_index=pad_id
    )


def train_vae(
    model: SmilesVAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: TrainConfig,
) -> List[dict]:
    """Eğitimi koştur, her epoch için metrik dict'i döner."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    pad_id = model.cfg.pad_id

    total_steps = max(1, cfg.epochs * len(train_loader))
    warmup_steps = max(1, int(total_steps * cfg.beta_warmup_frac))
    step = 0

    history: List[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = {"loss": 0.0, "rec": 0.0, "kl": 0.0, "n": 0}
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        for batch in pbar:
            batch = batch.to(device, non_blocking=True)
            beta = cfg.beta_max * min(1.0, step / warmup_steps)

            logits, mu, logvar = model(batch)
            target = batch[:, 1:]  # decoder shifts: predict x[1:] from x[:-1]
            rec = reconstruction_loss(logits, target, pad_id)
            kl = kl_divergence(mu, logvar)
            loss = rec + beta * kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            bs = batch.size(0)
            running["loss"] += float(loss.item()) * bs
            running["rec"] += float(rec.item()) * bs
            running["kl"] += float(kl.item()) * bs
            running["n"] += bs
            step += 1
            if step % cfg.log_every == 0:
                pbar.set_postfix(
                    loss=f"{running['loss']/running['n']:.3f}",
                    rec=f"{running['rec']/running['n']:.3f}",
                    kl=f"{running['kl']/running['n']:.3f}",
                    beta=f"{beta:.2f}",
                )

        train_metrics = {k: v / max(running["n"], 1) for k, v in running.items() if k != "n"}

        # validation
        model.eval()
        v_run = {"loss": 0.0, "rec": 0.0, "kl": 0.0, "n": 0}
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits, mu, logvar = model(batch)
                target = batch[:, 1:]
                rec = reconstruction_loss(logits, target, pad_id)
                kl = kl_divergence(mu, logvar)
                loss = rec + cfg.beta_max * kl
                bs = batch.size(0)
                v_run["loss"] += float(loss.item()) * bs
                v_run["rec"] += float(rec.item()) * bs
                v_run["kl"] += float(kl.item()) * bs
                v_run["n"] += bs
        val_metrics = {k: v / max(v_run["n"], 1) for k, v in v_run.items() if k != "n"}

        elapsed = time.time() - t0
        print(
            f"[ep {epoch}] train: loss={train_metrics['loss']:.3f} rec={train_metrics['rec']:.3f} kl={train_metrics['kl']:.3f}"
            f"  val: loss={val_metrics['loss']:.3f} rec={val_metrics['rec']:.3f} kl={val_metrics['kl']:.3f}"
            f"  ({elapsed:.1f}s)"
        )
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

    return history

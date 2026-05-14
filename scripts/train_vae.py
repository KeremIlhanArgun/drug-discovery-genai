"""VAE eğitimi script'i: data yükle, model kur, eğit, checkpoint kaydet, validity raporla."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from rdkit import Chem
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import SmilesDataset, SmilesTokenizer, load_split
from src.model import SmilesVAE, VAEConfig
from src.train import TrainConfig, train_vae
from src.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data", "processed"))
    p.add_argument("--ckpt-dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--subset", type=int, default=20000,
                   help="Train alt-örneklem boyutu (hız için).")
    p.add_argument("--val-subset", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--max-len", type=int, default=62)
    p.add_argument("--n-eval-samples", type=int, default=200)
    return p.parse_args()


def quick_validity(model: SmilesVAE, tok: SmilesTokenizer, n: int, device) -> dict:
    """Eğitim sonu hızlı sanity: n örnek üret, RDKit'le validity raporla."""
    ids_list = model.sample(n, device=device, temperature=1.0)
    smis = [tok.decode(ids) for ids in ids_list]
    valid = [s for s in smis if s and Chem.MolFromSmiles(s) is not None]
    unique = len({Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in valid})
    return {
        "n_total": n,
        "n_valid": len(valid),
        "validity": len(valid) / n,
        "uniqueness_among_valid": unique / max(len(valid), 1),
        "examples": valid[:8],
    }


def main() -> None:
    args = parse_args()
    set_seed(42)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = get_device()
    print("device:", device)

    # data
    split = load_split(args.data_dir)
    tok = SmilesTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    train_smis = split["train"][: args.subset]
    val_smis = split["val"][: args.val_subset]
    print(f"train: {len(train_smis)}  val: {len(val_smis)}  vocab: {tok.vocab_size}")

    train_ds = SmilesDataset(train_smis, tok, max_len=tok.max_len)
    val_ds = SmilesDataset(val_smis, tok, max_len=tok.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # model
    cfg = VAEConfig(
        vocab_size=tok.vocab_size,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        max_len=tok.max_len,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
    )
    model = SmilesVAE(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M")

    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    t0 = time.time()
    history = train_vae(model, train_loader, val_loader, device, train_cfg)
    train_time = time.time() - t0
    print(f"toplam eğitim süresi: {train_time/60:.1f} dk")

    # save
    ckpt_path = os.path.join(args.ckpt_dir, "vae.pt")
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.to_dict(),
            "history": history,
            "train_time_sec": train_time,
        },
        ckpt_path,
    )
    tok.save(os.path.join(args.ckpt_dir, "tokenizer.json"))
    with open(os.path.join(args.ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    print(f"checkpoint: {ckpt_path}")

    # quick validity sanity
    print(f"\n--- sampling {args.n_eval_samples} molekül (validity sanity) ---")
    sanity = quick_validity(model, tok, args.n_eval_samples, device)
    print(json.dumps(sanity, indent=2, ensure_ascii=False))
    with open(os.path.join(args.ckpt_dir, "train_sanity.json"), "w") as f:
        json.dump(sanity, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

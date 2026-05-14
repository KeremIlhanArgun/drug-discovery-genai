"""5000 örnek üret, tüm metrikleri ve property dağılımlarını kaydet."""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RDLogger.DisableLog("rdApp.*")

from src.data import load_split
from src.generate import load_model, sample_smiles
from src.metrics import canonicalize, evaluate_all
from src.properties import logp, mol_weight, qed, tpsa
from src.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "vae.pt"))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data", "processed"))
    p.add_argument("--out-dir", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=256)
    return p.parse_args()


def compute_props(smiles_list):
    rows = []
    for s in smiles_list:
        try:
            rows.append({
                "smiles": s,
                "qed": qed(s),
                "logp": logp(s),
                "mw": mol_weight(s),
                "tpsa": tpsa(s),
            })
        except Exception:
            continue
    return pd.DataFrame(rows).dropna()


def plot_distributions(gen_df: pd.DataFrame, train_df: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(
        axes,
        ["qed", "logp", "mw"],
        ["QED (drug-likeness)", "logP (lipofilisite)", "MW (g/mol)"],
    ):
        bins = 40
        ax.hist(train_df[col].values, bins=bins, alpha=0.5, label="QM9 train", density=True)
        ax.hist(gen_df[col].values, bins=bins, alpha=0.6, label="generated", density=True)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("density")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(42)
    os.makedirs(args.out_dir, exist_ok=True)

    device = get_device()
    print("device:", device)

    model, tok, payload = load_model(args.ckpt, device=device)
    print(f"vocab={tok.vocab_size}  latent={model.cfg.latent_dim}")

    print(f"sampling {args.n} molekül...")
    raw = sample_smiles(model, tok, args.n, temperature=args.temperature,
                        device=device, batch_size=args.batch)

    # train kanonik kümesi (novelty için)
    split = load_split(args.data_dir)
    train_canon = {canonicalize(s) for s in split["train"]}
    train_canon.discard(None)

    print("metrikler hesaplanıyor...")
    res = evaluate_all(raw, train_canon)  # type: ignore[arg-type]
    summary = {k: v for k, v in res.items() if k != "valid_canon"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # property csv (üretilenler)
    gen_df = compute_props(res["valid_canon"])
    gen_df.to_csv(os.path.join(args.out_dir, "properties.csv"), index=False)

    # train propertyleri (overlay için 5000 örneklem yeter)
    train_sample = list(split["train"])[:5000]
    train_df = compute_props(train_sample)

    # özet metrikler + property özet istatistikleri
    summary["mean_qed_generated"] = float(gen_df["qed"].mean()) if len(gen_df) else None
    summary["mean_logp_generated"] = float(gen_df["logp"].mean()) if len(gen_df) else None
    summary["mean_mw_generated"] = float(gen_df["mw"].mean()) if len(gen_df) else None
    summary["mean_qed_train"] = float(train_df["qed"].mean())
    summary["mean_logp_train"] = float(train_df["logp"].mean())
    summary["mean_mw_train"] = float(train_df["mw"].mean())
    # Streamlit demoda gösterebileceğimiz birkaç örnek
    summary["sample_valid"] = list(set(res["valid_canon"]))[:12]

    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_distributions(
        gen_df, train_df,
        os.path.join(args.out_dir, "property_distributions.png"),
    )
    print("kaydedildi: outputs/results.json, properties.csv, property_distributions.png")


if __name__ == "__main__":
    main()

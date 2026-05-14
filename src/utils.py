"""Yardımcı fonksiyonlar: seed, device, çizim."""
from __future__ import annotations

import os
import random
from typing import Iterable, List

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Draw

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Tüm rastgelelik kaynaklarını sabitle (tekrar üretilebilirlik)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Apple Silicon için MPS, yoksa CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def draw_smiles_grid(
    smiles_list: Iterable[str],
    out_path: str,
    mols_per_row: int = 4,
    img_size: int = 250,
    legends: List[str] | None = None,
) -> None:
    """Bir SMILES listesinden ızgara halinde molekül resmi kaydet."""
    smiles_list = list(smiles_list)
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    valid = [(m, s) for m, s in zip(mols, smiles_list) if m is not None]
    if not valid:
        raise ValueError("Çizilecek geçerli molekül yok.")
    mols, smis = zip(*valid)
    if legends is None:
        legends = list(smis)
    img = Draw.MolsToGridImage(
        list(mols),
        molsPerRow=mols_per_row,
        subImgSize=(img_size, img_size),
        legends=legends[: len(mols)],
    )
    img.save(out_path)

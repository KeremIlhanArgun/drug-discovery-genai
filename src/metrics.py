"""Üretilen molekülleri değerlendirme: validity / uniqueness / novelty / diversity."""
from __future__ import annotations

from typing import Iterable, List, Optional, Set, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def canonicalize(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(m, canonical=True)
    except Exception:
        return None


def validity(smiles: Iterable[str]) -> Tuple[float, List[str]]:
    """RDKit'in parse + sanitize edebildiği oran ve geçerli kanonik liste."""
    smis = list(smiles)
    valid_canon: List[str] = []
    for s in smis:
        c = canonicalize(s)
        if c is not None and len(c) > 0:
            valid_canon.append(c)
    return (len(valid_canon) / max(len(smis), 1)), valid_canon


def uniqueness(valid_canon: List[str]) -> float:
    """Geçerli moleküllerin kanonik tekillik oranı."""
    if not valid_canon:
        return 0.0
    return len(set(valid_canon)) / len(valid_canon)


def novelty(valid_canon: List[str], train_canon: Set[str]) -> float:
    """Train'de bulunmayan kanonik üretimlerin oranı."""
    uniq = set(valid_canon)
    if not uniq:
        return 0.0
    return sum(1 for s in uniq if s not in train_canon) / len(uniq)


def _morgan_fp(smi: str, radius: int = 2, n_bits: int = 2048):
    """Morgan/ECFP4 fingerprint — radius=2 yerel komşulukları yakalar (ilaç için yaygın)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)


def internal_diversity(
    valid_canon: List[str], radius: int = 2, n_bits: int = 2048, max_n: int = 1000
) -> float:
    """1 - mean pairwise Tanimoto on Morgan FPs. Yüksek = çeşitli."""
    fps = [_morgan_fp(s, radius, n_bits) for s in valid_canon[:max_n]]
    fps = [f for f in fps if f is not None]
    n = len(fps)
    if n < 2:
        return 0.0
    sims: List[float] = []
    for i in range(n):
        # j>i tüm benzerlikler tek seferde
        s = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        sims.extend(s)
    if not sims:
        return 0.0
    return 1.0 - float(np.mean(sims))


def evaluate_all(
    generated: List[str], train_canon: Set[str]
) -> dict:
    """Tüm metrikleri tek dict olarak hesapla."""
    val_frac, valid_canon = validity(generated)
    uniq = uniqueness(valid_canon)
    nov = novelty(valid_canon, train_canon)
    div = internal_diversity(valid_canon)
    return {
        "n_generated": len(generated),
        "validity": val_frac,
        "uniqueness": uniq,
        "novelty": nov,
        "internal_diversity": div,
        "n_valid": len(valid_canon),
        "n_unique_valid": len(set(valid_canon)),
        "valid_canon": valid_canon,
    }

"""RDKit ile temel ilaç özellikleri: QED, logP, MW, TPSA."""
from __future__ import annotations

from typing import Optional

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED


def _mol(smi: str):
    return Chem.MolFromSmiles(smi)


def qed(smi: str) -> Optional[float]:
    """Quantitative Estimate of Drug-likeness (Bickerton 2012). 0..1, yüksek=ilaç-benzeri."""
    m = _mol(smi)
    return float(QED.qed(m)) if m is not None else None


def logp(smi: str) -> Optional[float]:
    """Crippen logP (oktanol/su dağılım katsayısı tahmini, lipofilisite)."""
    m = _mol(smi)
    return float(Crippen.MolLogP(m)) if m is not None else None


def mol_weight(smi: str) -> Optional[float]:
    """Moleküler ağırlık (Da)."""
    m = _mol(smi)
    return float(Descriptors.MolWt(m)) if m is not None else None


def tpsa(smi: str) -> Optional[float]:
    """Topolojik polar yüzey alanı (Å²); pasif emilim için indikatör."""
    m = _mol(smi)
    return float(Descriptors.TPSA(m)) if m is not None else None

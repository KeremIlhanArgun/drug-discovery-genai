"""Veri pipeline: indir, kanonikleştir, filtrele, tokenize et, Dataset."""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import tarfile
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset
from tqdm import tqdm

# RDKit'in geçersiz SMILES için verdiği gürültülü uyarıları kapat
RDLogger.DisableLog("rdApp.*")

QM9_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/gdb9.tar.gz"

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


def canonicalize_smiles(smi: str) -> Optional[str]:
    """RDKit ile kanonik SMILES döner, parse edilemezse None."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def download_qm9(data_dir: str) -> str:
    """QM9 tar.gz dosyasını indir; mevcutsa atla. Tar yolunu döner."""
    os.makedirs(data_dir, exist_ok=True)
    tgz_path = os.path.join(data_dir, "gdb9.tar.gz")
    if os.path.exists(tgz_path) and os.path.getsize(tgz_path) > 1_000_000:
        return tgz_path
    print(f"QM9 indiriliyor: {QM9_URL}")
    with requests.get(QM9_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tgz_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc="QM9"
        ) as pbar:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return tgz_path


def extract_qm9_smiles(tgz_path: str, max_count: Optional[int] = None,
                        cache_dir: Optional[str] = None) -> List[str]:
    """gdb9.sdf'den RDKit ile molekül oku, SMILES'e çevir. Cache'leyebilir."""
    if cache_dir is None:
        cache_dir = os.path.dirname(tgz_path)
    cache_path = os.path.join(cache_dir, "qm9_smiles.txt")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = [line.strip() for line in f if line.strip()]
        if max_count:
            return cached[:max_count]
        return cached

    sdf_path = os.path.join(cache_dir, "gdb9.sdf")
    if not os.path.exists(sdf_path):
        print("SDF tar'dan çıkarılıyor (~235 MB)...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extract("gdb9.sdf", path=cache_dir)

    suppl = Chem.SDMolSupplier(sdf_path, removeHs=True, sanitize=True)
    smiles: List[str] = []
    for mol in tqdm(suppl, desc="SDF -> SMILES"):
        if mol is None:
            continue
        try:
            s = Chem.MolToSmiles(mol, canonical=False)
            if s:
                smiles.append(s)
        except Exception:
            continue
        if max_count and len(smiles) >= max_count:
            break

    with open(cache_path, "w", encoding="utf-8") as f:
        f.write("\n".join(smiles))
    return smiles


def filter_and_clean(
    smiles: Iterable[str], max_len: int = 60
) -> List[str]:
    """Kanonikleştir, parse edilemeyenleri ve uzun olanları at, tekrarları kaldır."""
    seen: set[str] = set()
    cleaned: List[str] = []
    for s in tqdm(list(smiles), desc="filter"):
        c = canonicalize_smiles(s)
        if c is None or len(c) > max_len or len(c) < 2:
            continue
        if c in seen:
            continue
        seen.add(c)
        cleaned.append(c)
    return cleaned


def split_data(
    smiles: List[str], ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 42
) -> Dict[str, List[str]]:
    """80/10/10 train/val/test bölme (deterministik shuffle)."""
    import random
    rng = random.Random(seed)
    items = smiles[:]
    rng.shuffle(items)
    n = len(items)
    n_tr = int(n * ratios[0])
    n_va = int(n * ratios[1])
    return {
        "train": items[:n_tr],
        "val": items[n_tr : n_tr + n_va],
        "test": items[n_tr + n_va :],
    }


def save_split(split: Dict[str, List[str]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, smis in split.items():
        path = os.path.join(out_dir, f"{name}.csv")
        pd.DataFrame({"smiles": smis}).to_csv(path, index=False)


def load_split(out_dir: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for name in ("train", "val", "test"):
        path = os.path.join(out_dir, f"{name}.csv")
        out[name] = pd.read_csv(path)["smiles"].astype(str).tolist()
    return out


# -----------------------------------------------------------------------------
# Tokenizer
# -----------------------------------------------------------------------------

@dataclass
class SmilesTokenizer:
    """Karakter bazlı SMILES tokenizer (basit, hızlı, küçük vocab)."""

    stoi: Dict[str, int] = field(default_factory=dict)
    itos: Dict[int, str] = field(default_factory=dict)
    max_len: int = 64  # bos + içerik + eos

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def fit(self, smiles_list: Iterable[str]) -> None:
        chars = set()
        for s in smiles_list:
            chars.update(s)
        ordered = SPECIAL_TOKENS + sorted(chars)
        self.stoi = {c: i for i, c in enumerate(ordered)}
        self.itos = {i: c for c, i in self.stoi.items()}

    def encode(self, smi: str, pad_to: Optional[int] = None) -> List[int]:
        ids = [self.bos_id]
        for ch in smi:
            ids.append(self.stoi.get(ch, self.unk_id))
        ids.append(self.eos_id)
        if pad_to is not None:
            if len(ids) < pad_to:
                ids = ids + [self.pad_id] * (pad_to - len(ids))
            else:
                ids = ids[:pad_to]
        return ids

    def decode(self, ids: Iterable[int], stop_at_eos: bool = True) -> str:
        out: List[str] = []
        for i in ids:
            tok = self.itos.get(int(i), "")
            if tok == BOS:
                continue
            if tok == EOS:
                if stop_at_eos:
                    break
                continue
            if tok in (PAD, UNK):
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"stoi": self.stoi, "max_len": self.max_len},
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "SmilesTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        tok = cls(stoi=obj["stoi"], max_len=int(obj.get("max_len", 64)))
        tok.itos = {int(i): c for c, i in tok.stoi.items()}
        return tok


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class SmilesDataset(Dataset):
    """Padding'li tensorlar döner. Hedef = girdi (decoder içinde kaydır)."""

    def __init__(self, smiles: List[str], tokenizer: SmilesTokenizer, max_len: int = 64):
        self.smiles = smiles
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> torch.Tensor:
        ids = self.tok.encode(self.smiles[idx], pad_to=self.max_len)
        return torch.tensor(ids, dtype=torch.long)

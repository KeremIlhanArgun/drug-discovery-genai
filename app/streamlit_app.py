"""MolGen — VAE tabanlı küçük molekül üretici demo (Streamlit, tek sayfa)."""
from __future__ import annotations

import io
import json
import os
import sys
from typing import List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RDLogger.DisableLog("rdApp.*")

from src.generate import load_model, sample_smiles  # noqa: E402
from src.metrics import canonicalize  # noqa: E402
from src.properties import logp, mol_weight, qed, tpsa  # noqa: E402
from src.utils import get_device  # noqa: E402

CKPT = os.path.join(ROOT, "checkpoints", "vae.pt")
RESULTS_JSON = os.path.join(ROOT, "outputs", "results.json")

st.set_page_config(page_title="MolGen — AI Molecule Generator", page_icon="🧬", layout="wide")


# ---------------------------------------------------------------------------
# Ön yükleme (cache)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Model yükleniyor...")
def _load():
    device = get_device()
    model, tok, payload = load_model(CKPT, device=device)
    return model, tok, payload, device


@st.cache_data
def _load_results():
    if not os.path.exists(RESULTS_JSON):
        return None
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_unique_valid(
    model, tok, device, n_target: int, temperature: float, max_attempts: int = 10
) -> List[str]:
    """Hedef sayıda farklı + valid SMILES toplanana kadar örneklemeye devam et."""
    seen: set = set()
    out: List[str] = []
    attempts = 0
    while len(out) < n_target and attempts < max_attempts:
        raw = sample_smiles(model, tok, max(n_target * 2, 32),
                            temperature=temperature, device=device)
        for s in raw:
            c = canonicalize(s)
            if c is None or c in seen:
                continue
            seen.add(c)
            out.append(c)
            if len(out) >= n_target:
                break
        attempts += 1
    return out[:n_target]


def mol_image_bytes(smi: str, size: int = 280) -> bytes:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return b""
    img = Draw.MolToImage(mol, size=(size, size))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

st.markdown(
    "# MolGen — AI Molecule Generator 🧬\n"
    "Bir VAE (Variational Autoencoder), QM9 küçük molekül veri kümesinden "
    "öğrendiği örüntülerle yepyeni moleküller üretir. Aşağıda tek tıkla "
    "üretilen molekülleri yapıları ve **drug-likeness (QED)** + "
    "**lipofilisite (logP)** değerleriyle birlikte görüyorsunuz.",
)

# --- sidebar ----------------------------------------------------------------
results = _load_results()

with st.sidebar:
    st.header("⚙️ Üretim ayarları")
    n_mols = st.slider(
        "Üretilecek molekül sayısı",
        min_value=8, max_value=48, value=16, step=4,
        help="Modelden çekilecek örneklerden valid + unique olanlar gösterilir."
    )
    temperature = st.slider(
        "Sampling sıcaklığı",
        min_value=0.5, max_value=1.5, value=1.0, step=0.05,
        help="Düşük: daha 'güvenli' ve QM9'a yakın. Yüksek: daha çeşitli ama riskli."
    )
    generate_btn = st.button("🧪 Üret", type="primary", use_container_width=True)

    st.divider()
    st.subheader("📊 Model özeti")
    if results:
        col1, col2 = st.columns(2)
        col1.metric("Validity", f"{results['validity']*100:.1f}%")
        col2.metric("Uniqueness", f"{results['uniqueness']*100:.1f}%")
        col1.metric("Novelty", f"{results['novelty']*100:.1f}%")
        col2.metric("Diversity", f"{results['internal_diversity']:.2f}")
        st.caption(f"5000 örnek üzerinden değerlendirme — `outputs/results.json`")
    else:
        st.info("Henüz `evaluate.py` koşmamış görünüyor.")
    st.divider()
    st.subheader("🧠 Model")
    st.markdown(
        "- **Mimari:** GRU encoder–decoder VAE (latent dim 64)\n"
        "- **Veri:** QM9 (≤9 ağır atom)\n"
        "- **Vocab:** karakter bazlı SMILES\n"
        "- **Donanım:** Apple Silicon MPS"
    )

# --- main -------------------------------------------------------------------
model, tok, payload, device = _load()

if generate_btn:
    with st.spinner(f"{n_mols} molekül üretiliyor (T={temperature:.2f})..."):
        smis = generate_unique_valid(model, tok, device, n_mols, temperature)

    if not smis:
        st.error("Üretim başarısız — geçerli molekül bulunamadı, tekrar deneyin.")
    else:
        st.success(f"{len(smis)} valid + unique molekül üretildi.")

        # property hesapla
        rows = []
        for s in smis:
            rows.append({
                "smiles": s,
                "qed": qed(s),
                "logp": logp(s),
                "mw": mol_weight(s),
                "tpsa": tpsa(s),
            })
        df = pd.DataFrame(rows)

        # ızgara
        st.subheader("Üretilen moleküller")
        cols_per_row = 4
        for row_start in range(0, len(smis), cols_per_row):
            cols = st.columns(cols_per_row)
            for c, idx in zip(cols, range(row_start, min(row_start + cols_per_row, len(smis)))):
                s = smis[idx]
                with c:
                    st.image(mol_image_bytes(s), use_container_width=True)
                    st.code(s, language="text")
                    q = df.iloc[idx]["qed"]
                    lp = df.iloc[idx]["logp"]
                    mw = df.iloc[idx]["mw"]
                    st.markdown(
                        f"**QED:** {q:.2f}  ·  **logP:** {lp:.2f}  ·  **MW:** {mw:.0f}"
                    )

        # histogramlar
        st.subheader("Bu partinin property dağılımı")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
        axes[0].hist(df["qed"].dropna(), bins=12, color="#4C72B0", edgecolor="white")
        axes[0].set_title("QED")
        axes[0].set_xlabel("QED")
        axes[0].grid(alpha=0.3)
        axes[1].hist(df["logp"].dropna(), bins=12, color="#DD8452", edgecolor="white")
        axes[1].set_title("logP")
        axes[1].set_xlabel("logP")
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        # ham CSV indir
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "💾 Bu partiyi CSV indir", data=csv,
            file_name="generated_batch.csv", mime="text/csv"
        )
else:
    st.info("👈 Sol panelden molekül sayısını seçip **Üret**'e basın.")
    # değerlendirmeden gelen örneklerden bir önizleme göster
    if results and results.get("sample_valid"):
        st.subheader("Değerlendirme setinden örnek üretimler")
        sample_list = results["sample_valid"][:8]
        cols = st.columns(4)
        for c, s in zip(cols * 2, sample_list):
            with c:
                st.image(mol_image_bytes(s), use_container_width=True)
                st.code(s, language="text")

st.divider()
st.caption(
    "Final year project · QM9 + GRU-VAE · RDKit + PyTorch (MPS) + Streamlit. "
    "Üretimler tamamen modelin örneklemesidir; biyolojik aktivite garanti edilmez."
)

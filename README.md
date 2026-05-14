# MolGen — AI Molecule Generator (Final Year Project)

A character-level **SMILES VAE** trained on the **QM9** small-molecule dataset.
Generates novel drug-like molecules from a 64-dimensional latent space and serves
them through a polished single-page Streamlit demo.

> Visual centerpiece: the Streamlit app renders generated structures, computes
> per-molecule **QED / logP / MW**, and shows live evaluation metrics.

![demo banner](outputs/property_distributions.png)

## Highlights

| Metric | Value |
|---|---|
| Validity | **81.3 %** |
| Uniqueness (among valid) | **95.7 %** |
| Novelty (vs. QM9 train) | **61.2 %** |
| Internal diversity (1 − mean Tanimoto) | **0.93** |
| Mean QED (generated / train) | 0.460 / 0.460 |
| Mean logP (generated / train) | 0.25 / 0.28 |
| Training time on Apple M3 Pro (MPS) | **3.4 min** |

5000 samples, evaluated against the 80 % training canonical set.

## Quick start

```bash
# 1) install (Python 3.11 recommended)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) prepare data (downloads QM9 ~45 MB, builds tokenizer + 80/10/10 split)
python scripts/prepare_data.py

# 3) train the VAE (≈3–4 min on M3 Pro)
python scripts/train_vae.py --subset 20000 --epochs 12

# 4) evaluate (5000 samples, computes all metrics + property plots)
python scripts/evaluate.py --n 5000

# 5) launch the demo
streamlit run app/streamlit_app.py
```

The first command produces `outputs/sample_molecules.png` (a smoke-test grid of 8
canonical SMILES from QM9). The fourth produces `outputs/results.json`,
`outputs/properties.csv`, and `outputs/property_distributions.png`.

## Methodology

**Dataset.** QM9 (Ramakrishnan et al., 2014) contains ~134k stable organic
molecules with up to 9 heavy atoms (C, N, O, F). We extract SMILES from the SDF,
canonicalise with RDKit, drop duplicates and strings longer than 60 characters,
and split 80 / 10 / 10. Training uses a 20 000-molecule subset to fit a 30-minute
total compute budget on a laptop GPU (MPS).

**Model.**

- Character-level tokenizer with `<bos>/<eos>/<pad>/<unk>` (vocab size 30 on QM9).
- **Encoder:** Embedding(30→128) → 1-layer GRU(hidden 256) → linear heads to
  `μ` and `log σ²` of a 64-dim latent.
- **Reparametrisation:** `z = μ + σ · ε`, `ε ~ N(0, I)`.
- **Decoder:** linear `z → tanh → h₀`, GRU input is `[embed(token); z]` at every
  step (z fed as side information to combat KL collapse), linear → logits.
- **Loss:** masked cross-entropy + β·KL with linear β-annealing 0 → 1 over the
  first half of training. Adam, lr 1e-3, grad clip 1.0, batch 128, 12 epochs.

~0.70 M parameters in total.

**Evaluation.**

- **Validity** — fraction RDKit can parse + sanitise.
- **Uniqueness** — `|set(canon)| / |valid|`.
- **Novelty** — fraction of unique canon SMILES *not* in the training set.
- **Internal diversity** — `1 − mean pairwise Tanimoto` on Morgan/ECFP4
  fingerprints (radius 2, 2048 bits): ECFP4 captures the local atomic
  environments commonly used as drug-likeness descriptors.
- **Properties** — RDKit `QED`, `Crippen logP`, `MolWt`, `TPSA`.

## Project layout

```
drug-discovery-genai/
├── README.md
├── requirements.txt
├── data/                       # QM9 raw + processed (gitignored)
├── checkpoints/                # vae.pt + tokenizer + config (gitignored)
├── outputs/                    # plots + JSON metrics
├── src/
│   ├── data.py                 # download, canonicalise, split, tokenizer, Dataset
│   ├── model.py                # SmilesVAE (GRU encoder / GRU decoder)
│   ├── train.py                # CE + β·KL loop with annealing
│   ├── generate.py             # checkpoint loading + sampling
│   ├── metrics.py              # validity / uniqueness / novelty / diversity
│   ├── properties.py           # QED, logP, MW, TPSA via RDKit
│   └── utils.py                # seed, device (MPS), molecule drawing
├── scripts/
│   ├── prepare_data.py
│   ├── train_vae.py
│   └── evaluate.py
└── app/
    └── streamlit_app.py        # single-page polished demo
```

## Demo screenshot

The Streamlit app (run `streamlit run app/streamlit_app.py`):

- **Sidebar** — slider for batch size (8–48), sampling temperature, live
  evaluation metrics (validity / uniqueness / novelty / diversity), model card.
- **Main area** — a 4-column grid of generated structures with their canonical
  SMILES and **QED / logP / MW**, then per-batch QED and logP histograms.
- **Download** — CSV of the current batch.

## Reproducibility

All scripts seed Python, NumPy and PyTorch with `42`. The VAE checkpoint
includes the model state dict, the `VAEConfig` dict, and the training history
in a single `vae.pt` file; the tokenizer is saved alongside it as JSON.

## References

- D. Tang et al., *Generative Modeling for Small-Molecule Drug Discovery: A
  Review*, 2024.
- A. Gangwal et al., *Generative AI for Drug Design: A Practical Review*,
  *Drug Discovery Today*, 2024.
- E. Hoogeboom et al., *Equivariant Diffusion for Molecule Generation in 3D*,
  ICML 2022.
- R. Ramakrishnan et al., *Quantum chemistry structures and properties of 134
  kilo molecules*, *Sci. Data*, 2014. (QM9 dataset.)
- D. Rogers, M. Hahn, *Extended-Connectivity Fingerprints*, *J. Chem. Inf.
  Model.*, 2010. (ECFP / Morgan FP for diversity.)
- G. R. Bickerton et al., *Quantifying the chemical beauty of drugs*,
  *Nat. Chem.*, 2012. (QED.)

## Notes / honest limitations

- QM9 covers only ≤9 heavy-atom molecules — the demo therefore generates small
  fragments, *not* drug-sized scaffolds. This is a deliberate choice to fit the
  30-minute laptop training budget while keeping the chemistry authentic.
- The VAE is a baseline architecture; modern work uses graph diffusion or
  flow-based models for higher validity / property control. Those are listed
  in the references but out of scope for a 2-day solo project.
- The Streamlit app sometimes resamples a few extra batches to hit the
  requested unique-valid count. This is transparent to the user.

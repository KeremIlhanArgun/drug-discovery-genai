"""QM9'u indir, temizle, böl, kaydet. Smoke test: tokenizer round-trip + 8 molekül resmi."""
from __future__ import annotations

import argparse
import os
import sys

# proje kökünü PYTHONPATH'e ekle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import (
    SmilesDataset,
    SmilesTokenizer,
    download_qm9,
    extract_qm9_smiles,
    filter_and_clean,
    save_split,
    split_data,
)
from src.utils import draw_smiles_grid, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "data", "processed"))
    parser.add_argument("--max-len", type=int, default=60)
    parser.add_argument("--max-count", type=int, default=40000,
                        help="Hızlı çalışma için kullanılacak max ham SMILES.")
    parser.add_argument("--smoke-out",
                        default=os.path.join(ROOT, "outputs", "sample_molecules.png"))
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.smoke_out), exist_ok=True)

    tgz_path = download_qm9(args.data_dir)
    print("Tar yolu:", tgz_path)

    raw = extract_qm9_smiles(tgz_path, max_count=args.max_count)
    print(f"Ham QM9 SMILES: {len(raw)}")

    cleaned = filter_and_clean(raw, max_len=args.max_len)
    print(f"Temiz / kanonik / unique: {len(cleaned)}")

    split = split_data(cleaned)
    for k, v in split.items():
        print(f"  {k}: {len(v)}")
    save_split(split, args.out_dir)

    # Tokenizer'ı eğitimi tamamlanmış (kanonik) train üzerinden öğret
    tok = SmilesTokenizer(max_len=args.max_len + 2)
    tok.fit(split["train"])
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))
    print(f"Vocab boyutu: {tok.vocab_size}")

    # ROUND-TRIP TESTİ: 5 molekülde encode->decode aynı string'i vermeli
    samples = split["train"][:5]
    print("\n--- round-trip ---")
    all_ok = True
    for s in samples:
        ids = tok.encode(s)
        back = tok.decode(ids)
        ok = back == s
        all_ok = all_ok and ok
        print(f"{'OK' if ok else 'FAIL'}: {s} -> {back}")
    assert all_ok, "Tokenizer round-trip başarısız"

    # 8 molekülün resmini kaydet (smoke test çıktısı)
    smoke_smis = split["train"][:8]
    legends = [s for s in smoke_smis]
    draw_smiles_grid(smoke_smis, args.smoke_out, mols_per_row=4, legends=legends)
    print(f"\nSmoke resmi kaydedildi: {args.smoke_out}")

    # Dataset sanity
    ds = SmilesDataset(split["train"][:16], tok, max_len=tok.max_len)
    sample = ds[0]
    print(f"Dataset örnek tensör shape: {tuple(sample.shape)}, dtype={sample.dtype}")


if __name__ == "__main__":
    main()

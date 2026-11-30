"""
Mengubah 3 file CSV Book-Crossing (besar) menjadi 2 file kecil yang dipakai app.py:
  - data_model.csv.gz : rating eksplisit yang sudah difilter (user, judul, rating)
  - eda_stats.json    : ringkasan untuk tab Eksplorasi Data

Jalankan sekali di komputermu:
    python prepare_data.py            (CSV berada di folder yang sama)
    python prepare_data.py folder_csv (CSV berada di folder lain)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_USER = 10   # minimal rating per user
MIN_BUKU = 10   # minimal rating per buku

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out = Path(__file__).parent


def baca(nama, **kw):
    return pd.read_csv(src / nama, sep=";", encoding="latin-1", on_bad_lines="skip", **kw)


users = baca("BX-Users.csv")
ratings = baca("BX-Book-Ratings.csv")
books = baca("BX-Books.csv", low_memory=False)

# ---------------- statistik eksplorasi ----------------
umur = users[(users["Age"] >= 5) & (users["Age"] <= 100)]["Age"]
hist, tepi = np.histogram(umur, bins=30)

negara = users["Location"].str.split(",").str[-1].str.strip()
top_negara = negara.value_counts().head(10)

eksplisit = ratings[ratings["Book-Rating"] > 0]
n_user = eksplisit["User-ID"].nunique()
n_buku = eksplisit["ISBN"].nunique()

stat = {
    "n_user_total": int(users["User-ID"].nunique()),
    "pct_umur_kosong": float(users["Age"].isnull().mean() * 100),
    "n_rating_total": int(len(ratings)),
    "n_rating_eksplisit": int(len(eksplisit)),
    "rata_rating": float(eksplisit["Book-Rating"].mean()),
    "kepadatan": float(len(eksplisit) / (n_user * n_buku) * 100),
    "umur_hist": hist.tolist(),
    "umur_tepi": tepi.tolist(),
    "top_negara": {str(k): int(v) for k, v in top_negara.items()},
    "dist_rating": {str(k): int(v) for k, v in ratings["Book-Rating"].value_counts().sort_index().items()},
}
(out / "eda_stats.json").write_text(json.dumps(stat, ensure_ascii=False), encoding="utf-8")

# ---------------- preprocessing ----------------
df = eksplisit.merge(books[["ISBN", "Book-Title", "Book-Author"]], on="ISBN")
df = df.drop_duplicates(["User-ID", "Book-Title"])

jml_user = df["User-ID"].value_counts()
df = df[df["User-ID"].isin(jml_user[jml_user >= MIN_USER].index)]
jml_buku = df["Book-Title"].value_counts()
df = df[df["Book-Title"].isin(jml_buku[jml_buku >= MIN_BUKU].index)]

df = df[["User-ID", "Book-Title", "Book-Rating"]]
df.to_csv(out / "data_model.csv.gz", index=False, compression="gzip", encoding="utf-8")

print("Selesai.")
print("Baris data_model :", len(df))
print("User             :", df["User-ID"].nunique())
print("Buku             :", df["Book-Title"].nunique())

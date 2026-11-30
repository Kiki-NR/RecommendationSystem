from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from shiny import App, reactive, render, req, ui
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

DATA_DIR = Path(__file__).parent
MIN_USER = 10   # minimal rating per user
MIN_BUKU = 10   # minimal rating per buku


# ----------------------------------------------------------------------
# Load data & preprocessing (dijalankan sekali saat aplikasi start)
# ----------------------------------------------------------------------
def baca(nama, **kw):
    return pd.read_csv(
        DATA_DIR / nama, sep=";", encoding="latin-1", on_bad_lines="skip", **kw
    )


users = baca("BX-Users.csv")
ratings = baca("BX-Book-Ratings.csv")
books = baca("BX-Books.csv", low_memory=False, usecols=["ISBN", "Book-Title", "Book-Author"])

# --- statistik untuk eksplorasi ---
umur = users[(users["Age"] >= 5) & (users["Age"] <= 100)]["Age"]
negara = users["Location"].str.split(",").str[-1].str.strip()
top_negara = negara.value_counts().head(10).sort_values()
dist_rating = ratings["Book-Rating"].value_counts().sort_index()

eksplisit = ratings[ratings["Book-Rating"] > 0]
stat = {
    "n_user_total": users["User-ID"].nunique(),
    "pct_umur_kosong": users["Age"].isnull().mean() * 100,
    "n_rating_total": len(ratings),
    "n_rating_eksplisit": len(eksplisit),
    "rata_rating": eksplisit["Book-Rating"].mean(),
    "kepadatan": len(eksplisit)
    / (eksplisit["User-ID"].nunique() * eksplisit["ISBN"].nunique())
    * 100,
}

# --- preprocessing ---
df = eksplisit.merge(books, on="ISBN")
df = df.drop_duplicates(["User-ID", "Book-Title"])  # beda edisi = judul sama

jml_user = df["User-ID"].value_counts()
df = df[df["User-ID"].isin(jml_user[jml_user >= MIN_USER].index)]
jml_buku = df["Book-Title"].value_counts()
df = df[df["Book-Title"].isin(jml_buku[jml_buku >= MIN_BUKU].index)]

book_pivot = df.pivot_table(
    index="Book-Title", columns="User-ID", values="Book-Rating"
).fillna(0)
daftar_buku = list(book_pivot.index)

# --- model KNN (cosine) ---
model = NearestNeighbors(metric="cosine", algorithm="brute")
model.fit(csr_matrix(book_pivot.values))

# bebaskan memori yang tidak dipakai lagi
del books, ratings, eksplisit, users, negara


def rekomendasi_buku(judul, jumlah):
    posisi = np.where(book_pivot.index == judul)[0][0]
    jarak, indeks = model.kneighbors(
        book_pivot.iloc[posisi, :].values.reshape(1, -1), n_neighbors=jumlah + 1
    )
    return pd.DataFrame(
        {
            "No": range(1, jumlah + 1),
            "Judul": [book_pivot.index[i] for i in indeks[0][1:]],
            "Kemiripan": [round(1 - j, 3) for j in jarak[0][1:]],
        }
    )


def jalankan_evaluasi(n_user, K, seed):
    np.random.seed(seed)
    matriks = book_pivot.values.copy()  # buku x user

    jumlah_suka = (matriks >= 8).sum(axis=0)
    kandidat = np.where(jumlah_suka >= 3)[0]
    n_user = min(n_user, len(kandidat))
    user_test = np.random.choice(kandidat, size=n_user, replace=False)

    disembunyikan = {}
    for u in user_test:
        b = np.random.choice(np.where(matriks[:, u] >= 8)[0])
        disembunyikan[u] = b
        matriks[b, u] = 0

    sim = cosine_similarity(csr_matrix(matriks))
    populer = (matriks > 0).sum(axis=1)

    hit_cf = hit_pop = 0
    for u in user_test:
        sudah = np.where(matriks[:, u] > 0)[0]
        skor = sim[:, sudah].dot(matriks[sudah, u])
        skor[sudah] = -1
        if disembunyikan[u] in np.argsort(skor)[::-1][:K]:
            hit_cf += 1

        skor_pop = populer.astype(float).copy()
        skor_pop[sudah] = -1
        if disembunyikan[u] in np.argsort(skor_pop)[::-1][:K]:
            hit_pop += 1

    return {
        "kandidat": len(kandidat),
        "dipakai": n_user,
        "K": K,
        "cf": hit_cf / n_user * 100,
        "pop": hit_pop / n_user * 100,
    }


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
default_judul = "The Da Vinci Code" if "The Da Vinci Code" in daftar_buku else daftar_buku[0]

app_ui = ui.page_navbar(
    ui.nav_panel(
        "Rekomendasi",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_selectize(
                    "judul", "Pilih / ketik judul buku yang kamu suka", choices=[]
                ),
                ui.input_slider("jumlah", "Jumlah rekomendasi", 1, 20, 5),
                width=320,
            ),
            ui.layout_columns(
                ui.value_box("Jumlah buku", f"{book_pivot.shape[0]:,}"),
                ui.value_box("Jumlah user", f"{book_pivot.shape[1]:,}"),
                ui.value_box("Jumlah rating", f"{len(df):,}"),
            ),
            ui.card(
                ui.card_header(ui.output_text("judul_terpilih")),
                ui.output_data_frame("tabel_rekomendasi"),
            ),
        ),
    ),
    ui.nav_panel(
        "Eksplorasi Data",
        ui.layout_columns(
            ui.value_box("Jumlah user", f"{stat['n_user_total']:,}"),
            ui.value_box("Umur kosong", f"{stat['pct_umur_kosong']:.1f}%"),
            ui.value_box("Rating eksplisit (1-10)", f"{stat['n_rating_eksplisit']:,}"),
            ui.value_box("Rata-rata rating", f"{stat['rata_rating']:.2f}"),
            ui.value_box("Kepadatan matriks", f"{stat['kepadatan']:.4f}%"),
        ),
        ui.layout_columns(
            ui.card(ui.card_header("Distribusi Umur User"), ui.output_plot("plot_umur")),
            ui.card(ui.card_header("10 Negara dengan User Terbanyak"), ui.output_plot("plot_negara")),
        ),
        ui.card(
            ui.card_header("Distribusi Rating (0 = tidak memberi rating)"),
            ui.output_plot("plot_rating", height="300px"),
        ),
        ui.p(
            "Rating 0 adalah interaksi implisit, sedangkan rating 1-10 adalah rating "
            "eksplisit. Sistem rekomendasi ini hanya memakai rating eksplisit."
        ),
    ),
    ui.nav_panel(
        "Evaluasi",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_numeric("n_test", "Jumlah user test", 1000, min=100, max=5000, step=100),
                ui.input_numeric("k_top", "K (top-K)", 10, min=1, max=50),
                ui.input_numeric("seed", "Random seed", 42, min=0, max=9999),
                ui.input_action_button("jalankan", "Jalankan evaluasi", class_="btn-primary"),
                width=300,
            ),
            ui.markdown(
                "**Leave-one-out:** untuk tiap user test, 1 buku yang disukai "
                "(rating >= 8) disembunyikan, lalu dicek apakah buku itu muncul di "
                "**K rekomendasi teratas** (hit). Pembandingnya adalah baseline "
                "merekomendasikan buku yang paling banyak dirating."
            ),
            ui.output_ui("hasil_evaluasi"),
        ),
    ),
    title="📚 Rekomendasi Buku (Book-Crossing)",
)


# ----------------------------------------------------------------------
# Server
# ----------------------------------------------------------------------
def server(input, output, session):
    # daftar judul dikirim dari server (lebih ringan untuk ribuan pilihan)
    ui.update_selectize("judul", choices=daftar_buku, selected=default_judul, server=True)

    @render.text
    def judul_terpilih():
        return f"Jika suka: {input.judul()}" if input.judul() else "Pilih judul buku"

    @render.data_frame
    def tabel_rekomendasi():
        judul = input.judul()
        req(judul in book_pivot.index)
        return render.DataGrid(rekomendasi_buku(judul, input.jumlah()), width="100%")

    @render.plot
    def plot_umur():
        fig, ax = plt.subplots()
        ax.hist(umur, bins=30, color="steelblue")
        ax.set_xlabel("Umur")
        ax.set_ylabel("Jumlah user")
        return fig

    @render.plot
    def plot_negara():
        fig, ax = plt.subplots()
        ax.barh(top_negara.index, top_negara.values, color="orange")
        ax.set_xlabel("Jumlah user")
        return fig

    @render.plot
    def plot_rating():
        fig, ax = plt.subplots()
        ax.bar(dist_rating.index.astype(str), dist_rating.values, color="indianred")
        ax.set_xlabel("Rating")
        ax.set_ylabel("Jumlah")
        return fig

    @reactive.calc
    @reactive.event(input.jalankan)
    def hasil_eval():
        with ui.Progress() as p:
            p.set(message="Menjalankan evaluasi...", detail="Bisa memakan waktu.")
            return jalankan_evaluasi(
                int(input.n_test()), int(input.k_top()), int(input.seed())
            )

    @render.ui
    def hasil_evaluasi():
        if input.jalankan() == 0:
            return ui.p("Klik 'Jalankan evaluasi' untuk memulai.")
        h = hasil_eval()
        return ui.TagList(
            ui.p(f"User kandidat: {h['kandidat']:,} | user test dipakai: {h['dipakai']:,}"),
            ui.layout_columns(
                ui.value_box(f"Hit Rate {h['K']} - Collaborative Filtering", f"{h['cf']:.2f}%"),
                ui.value_box(f"Hit Rate {h['K']} - Baseline populer", f"{h['pop']:.2f}%"),
            ),
            ui.p(
                "Angka terlihat kecil karena harus menebak 1 buku dari ribuan buku "
                "dengan hanya K kesempatan. Hasil bisa berubah jika seed atau jumlah "
                "user test diganti."
            ),
        )


app = App(app_ui, server)

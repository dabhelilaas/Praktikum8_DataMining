import os
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
HASIL = "hasil"
os.makedirs(HASIL, exist_ok=True)

NUMERIK = [
    "semester", "umur", "jam_belajar_per_hari", "jam_sosmed_per_hari",
    "jam_tidur_mlm", "jam_olahraga_minggu", "pct_kehadiran",
    "jml_tugas_smt", "jml_praktikum_smt", "kegiatan_organisasi",
    "akses_lms_minggu", "stress_level", "ipk_smt_lalu", "ipk",
    "lama_studi_tahun"
]
TARGET = ["ipk", "lama_studi_tahun"]
FITUR_PERILAKU = [
    "semester", "umur", "jam_belajar_per_hari", "jam_sosmed_per_hari",
    "jam_tidur_mlm", "jam_olahraga_minggu", "pct_kehadiran",
    "jml_tugas_smt", "jml_praktikum_smt", "kegiatan_organisasi",
    "akses_lms_minggu", "stress_level", "ipk_smt_lalu"
]


def simpan(fig, nama):
    """Menyimpan grafik ke folder hasil agar bisa diperiksa kembali."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=150, bbox_inches="tight")
    plt.close(fig)


def cleaning(df):
    print("\n========== TAHAP 1: ADVANCED DATA CLEANING ==========")
    print("\n[1] Eksplorasi awal")
    print("Ukuran data:", df.shape)
    print("Kolom:", df.columns.tolist())
    print("\nTipe data:\n", df.dtypes)
    print("\nContoh 10 baris:\n", df.head(10).to_string(index=False))

    kolom_hist = [c for c in NUMERIK if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    axes = df[kolom_hist].hist(figsize=(14, 9), bins=25)
    fig = axes.ravel()[0].figure
    simpan(fig, "T01_eksplorasi.png")

    print("\n[2] Analisis missing")
    missing = pd.DataFrame({
        "jumlah_missing": df.isna().sum(),
        "persentase_missing": (df.isna().mean() * 100).round(2)
    }).sort_values("persentase_missing", ascending=False)
    print(missing.to_string())
    fig, ax = plt.subplots(figsize=(12, 5))
    missing["persentase_missing"].plot(kind="bar", ax=ax)
    ax.set_title("Persentase Missing per Kolom")
    ax.set_ylabel("Persentase (%)")
    ax.set_xlabel("Kolom")
    plt.xticks(rotation=65, ha="right")
    simpan(fig, "T02_missing.png")

    drop_kolom = missing[missing["persentase_missing"] > 90].index.tolist()
    if drop_kolom:
        print("Kolom dihapus karena missing >90%:", drop_kolom)
        df = df.drop(columns=drop_kolom)

    print("\n[3] Duplikat")
    duplikat_awal = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    print("Duplikat sebelum:", duplikat_awal)
    print("Duplikat sesudah:", int(df.duplicated().sum()))

    print("\n[4] Standardisasi label kategorikal")
    if "gender" in df.columns:
        df["gender"] = (df["gender"].astype("string").str.strip().str.lower()
                        .replace({
                            "pria": "Laki-laki", "laki-laki": "Laki-laki",
                            "laki laki": "Laki-laki", "perempuan": "Perempuan",
                            "wanita": "Perempuan"
                        }))
    if "prodi" in df.columns:
        df["prodi"] = (df["prodi"].astype("string").str.strip().str.lower()
                       .replace({
                           "teknik info": "Teknik Informatika",
                           "teknik informatika": "Teknik Informatika",
                           "si": "Sistem Informasi",
                           "sistem informasi": "Sistem Informasi",
                           "manajemen": "Manajemen",
                           "akuntansi": "Akuntansi",
                           "teknik sipil": "Teknik Sipil",
                           "teknik elektro": "Teknik Elektro"
                       }))
    if "status" in df.columns:
        df["status"] = df["status"].astype("string").str.strip().str.title()

    if "prodi" in df.columns:
        print("Distribusi prodi:\n", df["prodi"].value_counts(dropna=False))
        fig, ax = plt.subplots(figsize=(10, 5))
        df["prodi"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Distribusi Program Studi")
        ax.set_ylabel("Jumlah mahasiswa")
        plt.xticks(rotation=35, ha="right")
        simpan(fig, "T03_prodi.png")

    print("\n[5] Koreksi tipe data")
    for kolom in NUMERIK:
        if kolom in df.columns:
            df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    print("\n[6] Pemeriksaan outlier")
    # Batas IQR dicetak sebagai bahan identifikasi nilai ekstrem.
    for kolom in [c for c in NUMERIK if c in df.columns]:
        seri = df[kolom].dropna()
        if len(seri):
            q1, q3 = seri.quantile([0.25, 0.75])
            iqr = q3 - q1
            bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            print(f"{kolom}: batas IQR {bawah:.2f} sampai {atas:.2f}")

    kolom_box = [c for c in NUMERIK if c in df.columns]
    fig, ax = plt.subplots(figsize=(15, 7))
    df[kolom_box].plot(kind="box", ax=ax, rot=65)
    ax.set_title("Boxplot Sebelum Koreksi Nilai Tidak Wajar")
    simpan(fig, "T04_boxplot.png")

    # Nilai di luar rentang logis diubah menjadi NaN, bukan menghapus baris.
    batas_logis = {
        "semester": (1, 14), "umur": (15, 80),
        "jam_belajar_per_hari": (0, 24), "jam_sosmed_per_hari": (0, 24),
        "jam_tidur_mlm": (0, 24), "jam_olahraga_minggu": (0, 168),
        "pct_kehadiran": (0, 100), "jml_tugas_smt": (0, 100),
        "jml_praktikum_smt": (0, 100), "kegiatan_organisasi": (0, 100),
        "akses_lms_minggu": (0, 100), "stress_level": (1, 10),
        "ipk_smt_lalu": (0, 4), "ipk": (0, 4),
        "lama_studi_tahun": (2, 15)
    }
    for kolom, (bawah, atas) in batas_logis.items():
        if kolom in df.columns:
            tidak_wajar = (df[kolom] < bawah) | (df[kolom] > atas)
            jumlah = int(tidak_wajar.sum())
            if jumlah:
                print(f"{kolom}: {jumlah} nilai di luar rentang logis dijadikan NaN")
                df.loc[tidak_wajar, kolom] = np.nan

    print("\n[7] Imputasi")
    # Kolom numerik diisi median; kolom kategorikal diisi modus.
    for kolom in df.columns:
        if kolom in NUMERIK:
            median = df[kolom].median()
            df[kolom] = df[kolom].fillna(median)
        else:
            modus = df[kolom].mode(dropna=True)
            if len(modus):
                df[kolom] = df[kolom].fillna(modus.iloc[0])
            else:
                df[kolom] = df[kolom].fillna("Tidak diketahui")

    for kolom in NUMERIK:
        if kolom in df.columns:
            df[kolom] = pd.to_numeric(df[kolom], errors="coerce")
            df[kolom] = df[kolom].fillna(df[kolom].median())

    df = df.drop_duplicates().copy()
    print("Missing tersisa:", int(df.isna().sum().sum()))

    print("\n[8] Validasi dan korelasi")
    print("Ukuran data bersih:", df.shape)
    print("Total missing:", int(df.isna().sum().sum()))
    print("Total duplikat:", int(df.duplicated().sum()))
    kolom_korelasi = [c for c in NUMERIK if c in df.columns]
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(df[kolom_korelasi].corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Korelasi Variabel Numerik")
    simpan(fig, "T05_korelasi.png")
    df.to_csv(os.path.join(HASIL, "T06_data_bersih.csv"), index=False)
    return df


def clustering(df):
    print("\n========== TAHAP 2: K-MEANS + ELBOW ==========")
    fitur = [c for c in FITUR_PERILAKU if c in df.columns]
    X = df[fitur].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    daftar_k = list(range(2, 11))
    wcss, silhouette = [], []
    for k in daftar_k:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        label = model.fit_predict(X_scaled)
        wcss.append(model.inertia_)
        silhouette.append(silhouette_score(X_scaled, label, sample_size=min(5000, len(df)),
                                           random_state=SEED))
        print(f"k={k}: WCSS={model.inertia_:.2f}, silhouette={silhouette[-1]:.4f}")

    k_optimal = daftar_k[int(np.argmax(silhouette))]
    print("Jumlah klaster terpilih (silhouette tertinggi):", k_optimal)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(daftar_k, wcss, marker="o")
    axes[0].set_title("Metode Elbow (WCSS)")
    axes[0].set_xlabel("Jumlah klaster (k)")
    axes[0].set_ylabel("WCSS")
    axes[1].plot(daftar_k, silhouette, marker="o")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Jumlah klaster (k)")
    axes[1].set_ylabel("Silhouette")
    simpan(fig, "T07_elbow.png")

    model_final = KMeans(n_clusters=k_optimal, random_state=SEED, n_init=10)
    df["klaster"] = model_final.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=SEED)
    hasil_pca = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(hasil_pca[:, 0], hasil_pca[:, 1], c=df["klaster"],
                         cmap="viridis", s=8, alpha=0.6)
    ax.set_title("Visualisasi Klaster dengan PCA 2D")
    ax.set_xlabel("Komponen Utama 1")
    ax.set_ylabel("Komponen Utama 2")
    fig.colorbar(scatter, ax=ax, label="Klaster")
    simpan(fig, "T08_klaster.png")

    ringkasan_kolom = fitur + [c for c in TARGET if c in df.columns]
    profil = df.groupby("klaster")[ringkasan_kolom].mean().round(3)
    profil.to_csv(os.path.join(HASIL, "T09_profil_klaster.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    sns.boxplot(data=df, x="klaster", y="ipk", ax=axes[0])
    sns.boxplot(data=df, x="klaster", y="lama_studi_tahun", ax=axes[1])
    axes[0].set_title("IPK per Klaster")
    axes[1].set_title("Lama Studi per Klaster")
    simpan(fig, "T10_klaster_ipk.png")
    return df, k_optimal


def asosiasi(df):
    print("\n========== TAHAP 3: APRIORI & FP-GROWTH ==========")
    
    transaksi = []

    kolom_diskrit = {
        "belajar": "jam_belajar_per_hari",
        "sosmed": "jam_sosmed_per_hari",
        "tidur": "jam_tidur_mlm",
        "olahraga": "jam_olahraga_minggu",
        "kehadiran": "pct_kehadiran",
        "akses_lms": "akses_lms_minggu",
        "stress": "stress_level",
        "ipk": "ipk"
    }

    for prefix, kolom in kolom_diskrit.items():
        if kolom not in df.columns:
            continue

        kategori = pd.qcut(
            df[kolom],
            q=3,
            labels=False,
            duplicates="drop"
        )

        dummy = pd.get_dummies(
            kategori,
            prefix=prefix,
            dtype=bool
        )

        nama_kategori = {
            0: "Rendah",
            1: "Sedang",
            2: "Tinggi"
        }

        dummy.columns = [
            prefix + "=" + nama_kategori[int(c.split("_")[-1])]
            for c in dummy.columns
        ]

        transaksi.append(dummy)

    one_hot = pd.concat(transaksi, axis=1).astype(bool)

    print("Jumlah kolom item transaksi:", one_hot.shape[1])

    def buat_rules(itemsets):
        if itemsets.empty:
            return pd.DataFrame()
        try:
            rules = association_rules(itemsets, metric="lift", min_threshold=1.0)
            return rules[rules["confidence"] >= 0.55].sort_values(
                "lift", ascending=False
            )
        except (ValueError, KeyError):
            return pd.DataFrame()

    item_ap = apriori(
    one_hot,
    min_support=0.10,
    use_colnames=True,
    low_memory=True,
    max_len=3
)
    rules_ap = buat_rules(item_ap)
    item_fp = fpgrowth(
    one_hot,
    min_support=0.10,
    use_colnames=True,
    max_len=3
)
    rules_fp = buat_rules(item_fp)

    print(f"Apriori: {len(item_ap)} itemset, {len(rules_ap)} aturan")
    print(f"FP-Growth: {len(item_fp)} itemset, {len(rules_fp)} aturan")
    print("Jumlah itemset sama:", len(item_ap) == len(item_fp))
    print("Jumlah aturan sama:", len(rules_ap) == len(rules_fp))

    rules_ap.head(30).to_csv(os.path.join(HASIL, "T11_rules_apriori.csv"), index=False)
    rules_fp.head(30).to_csv(os.path.join(HASIL, "T11_rules_fpgrowth.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    if not rules_ap.empty:
        top = rules_ap.head(15).copy()
        label = top.apply(lambda r: ", ".join(map(str, r["antecedents"])) +
                          " -> " + ", ".join(map(str, r["consequents"])), axis=1)
        ax.barh(label[::-1], top["lift"][::-1])
    else:
        ax.text(0.5, 0.5, "Tidak ada aturan yang memenuhi ambang", ha="center")
    ax.set_title("15 Aturan Asosiasi Apriori dengan Lift Tertinggi")
    ax.set_xlabel("Lift")
    simpan(fig, "T12_top_rules.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    if not rules_ap.empty:
        ax.scatter(rules_ap["support"], rules_ap["confidence"],
                   s=np.clip(rules_ap["lift"] * 12, 10, 300), alpha=0.5,
                   label="Apriori")
    if not rules_fp.empty:
        ax.scatter(rules_fp["support"], rules_fp["confidence"],
                   s=np.clip(rules_fp["lift"] * 12, 10, 300), alpha=0.5,
                   marker="x", label="FP-Growth")
    ax.set_title("Perbandingan Support dan Confidence (ukuran = Lift)")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.legend()
    simpan(fig, "T13_support_conf.png")
    return item_ap, rules_ap, item_fp, rules_fp


def prediksi(df):
    print("\n========== TAHAP 4: PREDIKSI ==========")
    fitur = [c for c in FITUR_PERILAKU if c in df.columns]
    X = df[fitur]
    hasil_model = {}
    importance = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, target in zip(axes, TARGET):
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=SEED
        )
        model = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        hasil_model[target] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        print(f"{target}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")

        ax.scatter(y_test, pred, alpha=0.45, s=12)
        batas = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
        ax.plot(batas, batas, linestyle="--")
        ax.set_title(f"Aktual vs Prediksi: {target}")
        ax.set_xlabel("Nilai aktual")
        ax.set_ylabel("Nilai prediksi")

        for nama, nilai in zip(fitur, model.feature_importances_):
            importance.append({"target": target, "fitur": nama, "importance": nilai})

    simpan(fig, "T14_prediksi.png")
    imp = pd.DataFrame(importance)
    imp.to_csv(os.path.join(HASIL, "T16_importance.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, target in zip(axes, TARGET):
        data = imp[imp["target"] == target].sort_values("importance", ascending=True)
        ax.barh(data["fitur"], data["importance"])
        ax.set_title(f"Feature Importance: {target}")
        ax.set_xlabel("Importance")
    simpan(fig, "T15_feature_importance.png")
    return hasil_model, imp


def tulis_laporan(df, k, item_ap, rules_ap, item_fp, rules_fp, metrik, importance):
    """Membuat laporan teks otomatis dari hasil proses, bukan angka perkiraan."""
    path = os.path.join(HASIL, "laporan_kesimpulan.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("LAPORAN KESIMPULAN PRAKTIKUM 8 DATA MINING\n")
        f.write("=" * 48 + "\n\n")
        f.write(f"1. Data bersih memiliki {df.shape[0]} baris dan {df.shape[1]} kolom.\n")
        f.write(f"2. Jumlah klaster K-Means terpilih adalah {k}.\n")
        f.write(f"3. Apriori menghasilkan {len(item_ap)} itemset dan {len(rules_ap)} aturan.\n")
        f.write(f"   FP-Growth menghasilkan {len(item_fp)} itemset dan {len(rules_fp)} aturan.\n")
        f.write(f"   Jumlah itemset sama: {len(item_ap) == len(item_fp)}.\n")
        f.write(f"   Jumlah aturan sama: {len(rules_ap) == len(rules_fp)}.\n\n")
        f.write("4. Tiga aturan asosiasi Apriori dengan lift tertinggi:\n")
        if not rules_ap.empty:
            for i, (_, r) in enumerate(rules_ap.head(3).iterrows(), start=1):
                f.write(f"   {i}. {set(r['antecedents'])} -> {set(r['consequents'])}; "
                        f"lift = {r['lift']:.4f}, confidence = {r['confidence']:.4f}.\n")
        else:
            f.write("   Tidak ada aturan yang memenuhi ambang yang ditentukan.\n")
        f.write("\n5. Hasil evaluasi model prediksi:\n")
        for target, nilai in metrik.items():
            f.write(f"   {target}: MAE={nilai['MAE']:.4f}, "
                    f"RMSE={nilai['RMSE']:.4f}, R2={nilai['R2']:.4f}.\n")
        f.write("\n6. Fitur paling berpengaruh:\n")
        for target in TARGET:
            data = importance[importance["target"] == target].sort_values(
                "importance", ascending=False
            )
            if not data.empty:
                r = data.iloc[0]
                f.write(f"   Untuk {target}, fitur teratas adalah {r['fitur']} "
                        f"(importance={r['importance']:.4f}).\n")
        f.write("\n7. Kesimpulan:\n")
        f.write("   Gunakan profil rata-rata klaster pada T09_profil_klaster.csv, "
                "aturan asosiasi pada file T11, serta feature importance untuk "
                "menjelaskan pola perilaku yang berkaitan dengan IPK dan lama studi. "
                "Ingat bahwa asosiasi dan prediksi tidak otomatis membuktikan sebab-akibat.\n")
    print("\nLaporan tersimpan:", path)


def main():
    nama_csv = "perilaku_mahasiswa.csv"
    if not os.path.exists(nama_csv):
        raise FileNotFoundError(
            f"File '{nama_csv}' tidak ditemukan. Letakkan CSV satu folder dengan file Python."
        )

    data = pd.read_csv(nama_csv)
    data = cleaning(data)
    data, k = clustering(data)
    item_ap, rules_ap, item_fp, rules_fp = asosiasi(data)
    metrik, importance = prediksi(data)
    tulis_laporan(data, k, item_ap, rules_ap, item_fp, rules_fp, metrik, importance)

    print("\nSELESAI. Semua hasil tersimpan di folder 'hasil'.")


if __name__ == "__main__":
    main()

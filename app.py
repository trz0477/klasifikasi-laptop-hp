import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Klasifikasi & Pencarian Laptop/HP", layout="wide")
st.title("Klasifikasi & Pencarian Laptop & Smartphone")

# Fungsi format Rupiah: Rp.1.099.000
def format_rp(nilai):
    return "Rp." + f"{int(nilai):,}".replace(",", ".")

# Fungsi agregasi feature_importances_ Random Forest ke nama fitur asli
def hitung_pentingnya_fitur(df_fitur, target_y, num_cols, cat_cols, n_estimators=100):
    preproc = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    rf_pipe = Pipeline([
        ("preproses", preproc),
        ("model", RandomForestClassifier(n_estimators=n_estimators, random_state=42))
    ])
    rf_pipe.fit(df_fitur, target_y)

    nama_fitur_olahn = rf_pipe.named_steps["preproses"].get_feature_names_out()
    bobot_olahn = rf_pipe.named_steps["model"].feature_importances_

    skor_asli = {col: 0.0 for col in df_fitur.columns}
    for nama, bobot in zip(nama_fitur_olahn, bobot_olahn):
        if nama.startswith("num__"):
            kol_asal = nama.replace("num__", "", 1)
        elif nama.startswith("cat__"):
            sisa = nama.replace("cat__", "", 1)
            # Cocokkan dengan nama kolom kategorikal asli terpanjang yang cocok di awal
            kandidat = [c for c in cat_cols if sisa.startswith(f"{c}_")]
            kol_asal = max(kandidat, key=len) if kandidat else sisa.split("_")[0]
        else:
            kol_asal = nama

        if kol_asal in skor_asli:
            skor_asli[kol_asal] += float(bobot)

    hasil_df = pd.DataFrame({
        "Fitur": list(skor_asli.keys()),
        "Pengaruh_RF": list(skor_asli.values())
    }).sort_values("Pengaruh_RF", ascending=False).reset_index(drop=True)

    hasil_df["Persentase (%)"] = (hasil_df["Pengaruh_RF"] * 100).round(2)
    return hasil_df

# 1. Pilih Dataset
jenis = st.selectbox("Pilih Perangkat", ["Laptop", "Smartphone (HP)"])

if jenis == "Laptop":
    df = pd.read_excel("Dataset_Laptop_Lengkap_2026_13_Merk_2400 (1).xlsx", sheet_name="Dataset_Laptop_2400")
    kolom_model = "Model_Laptop"
    kolom_storage = "Penyimpanan_SSD_GB"
    kolom_tampil = ["Merek", "Model_Laptop", "Prosesor", "RAM_GB", "Penyimpanan_SSD_GB", "Jenis_Layar", "Ukuran_Layar_Inci", "Harga_Rp", "Kelas_Harga"]
    buang = ["No", "Model_Laptop", "Seri_Laptop", "Harga_Rp", "Era_Produk", "Kelas_Harga"]
else:
    df = pd.read_excel("Dataset_Smartphone_Update_2026_20_Merk_2400.xlsx", sheet_name="Dataset_Smartphone_2400")
    kolom_model = "Model_HP"
    kolom_storage = "Penyimpanan_GB"
    kolom_tampil = ["Merek", "Model_HP", "Prosesor", "RAM_GB", "Penyimpanan_GB", "Jenis_Layar", "Ukuran_Layar_Inci", "Harga_Rp", "Kelas_Harga"]
    buang = ["No", "Model_HP", "Seri_HP", "Varian_Warna", "Harga_Rp", "Era_Produk", "Kelas_Harga"]

tab1, tab2 = st.tabs(["🔍 Cari Perangkat", "🤖 Klasifikasi Kelas Harga (k-NN & RF)"])

# ==========================================
# TAB 1: PENCARIAN & FILTER PERANGKAT
# ==========================================
with tab1:
    st.subheader(f"Filter Spesifikasi & Harga {jenis}")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Filter Range Harga dengan tampilan Rupiah
        min_harga, max_harga = int(df["Harga_Rp"].min()), int(df["Harga_Rp"].max())
        range_harga = st.slider(
            "Range Harga (Rp)",
            min_harga,
            max_harga,
            (min_harga, max_harga),
            step=500000
        )
        st.caption(f"Harga dipilih: **{format_rp(range_harga[0])}** s/d **{format_rp(range_harga[1])}**")

        # Filter Merk
        merk_pilih = st.multiselect("Merek", sorted(df["Merek"].unique()))

        # Filter Tipe Level / Kelas Harga
        level_pilih = st.multiselect("Tipe Level (Kelas Harga)", sorted(df["Kelas_Harga"].unique()))

    with col2:
        # Filter Prosesor
        prosesor_pilih = st.multiselect("Prosesor", sorted(df["Prosesor"].unique()))

        # Filter RAM
        ram_pilih = st.multiselect("RAM (GB)", sorted(df["RAM_GB"].unique()))

        # Filter Penyimpanan
        storage_pilih = st.multiselect("Penyimpanan (GB)", sorted(df[kolom_storage].unique()))

    with col3:
        # Filter Jenis Layar
        layar_pilih = st.multiselect("Jenis Layar", sorted(df["Jenis_Layar"].unique()))

        # Filter Ukuran Layar
        min_layar, max_layar = float(df["Ukuran_Layar_Inci"].min()), float(df["Ukuran_Layar_Inci"].max())
        range_layar = st.slider("Ukuran Layar (Inci)", min_layar, max_layar, (min_layar, max_layar), step=0.1)

    # Terapkan Filter ke DataFrame
    hasil = df[
        (df["Harga_Rp"].between(range_harga[0], range_harga[1])) &
        (df["Ukuran_Layar_Inci"].between(range_layar[0], range_layar[1]))
    ]

    if merk_pilih:
        hasil = hasil[hasil["Merek"].isin(merk_pilih)]
    if level_pilih:
        hasil = hasil[hasil["Kelas_Harga"].isin(level_pilih)]
    if prosesor_pilih:
        hasil = hasil[hasil["Prosesor"].isin(prosesor_pilih)]
    if ram_pilih:
        hasil = hasil[hasil["RAM_GB"].isin(ram_pilih)]
    if storage_pilih:
        hasil = hasil[hasil[kolom_storage].isin(storage_pilih)]
    if layar_pilih:
        hasil = hasil[hasil["Jenis_Layar"].isin(layar_pilih)]

    st.write(f"**Ditemukan {len(hasil)} produk yang sesuai:**")

    if hasil.empty:
        st.warning("Maaf, Perangkat yang anda cari tidak dapat ditemukan. Coba longgarkan range harga atau kurangi beberapa pilihan filter.")
    else:
        c_sort1, c_sort2 = st.columns([2, 1])
        kolom_sort = c_sort1.selectbox(
            "Urutkan berdasarkan kolom",
            kolom_tampil,
            index=kolom_tampil.index("Harga_Rp") if "Harga_Rp" in kolom_tampil else 0,
            key=f"sort_kol_{jenis}"
        )
        arah_sort = c_sort2.radio(
            "Urutan",
            ["Ascending (ASC)", "Descending (DESC)"],
            horizontal=True,
            key=f"sort_arah_{jenis}"
        )

        ascending_bool = arah_sort.startswith("Ascending")
        hasil_terurut = hasil.sort_values(by=kolom_sort, ascending=ascending_bool, kind="mergesort")

        tampil_df = hasil_terurut[kolom_tampil].copy()
        tampil_df["Harga_Rp"] = tampil_df["Harga_Rp"].apply(format_rp)
        st.dataframe(tampil_df, use_container_width=True, hide_index=True)

    # Siapkan fitur spesifikasi sekali untuk dipakai k-NN similarity & Random Forest importance
    X_spek = df.drop(columns=buang)
    num_spek = X_spek.select_dtypes(include="number").columns.tolist()
    cat_spek = X_spek.select_dtypes(exclude="number").columns.tolist()

    # ------------------------------------------
    # PENCARIAN KEMIRIPAN DENGAN k-NN
    # ------------------------------------------
    st.divider()
    st.subheader("🔎 Cari Perangkat Paling Mirip (k-NN Similarity)")

    opsi_df = df.reset_index().copy()
    opsi_df["Label_Perangkat"] = (
        opsi_df["Merek"].astype(str) + " - " +
        opsi_df[kolom_model].astype(str) + " (" +
        opsi_df["RAM_GB"].astype(str) + "GB / " +
        opsi_df[kolom_storage].astype(str) + "GB - " +
        opsi_df["Harga_Rp"].apply(format_rp) + ")"
    )

    c_k1, c_k2 = st.columns([3, 1])
    pilihan_label = c_k1.selectbox(
        "Pilih perangkat acuan:",
        opsi_df["Label_Perangkat"].tolist(),
        key=f"knn_acuan_{jenis}"
    )
    jumlah_mirip = c_k2.slider("Jumlah rekomendasi mirip", 1, 10, 5, key=f"knn_top_n_{jenis}")

    preproses_mirip = ColumnTransformer([
        ("num", StandardScaler(), num_spek),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_spek)
    ])

    vektor_data = preproses_mirip.fit_transform(X_spek)
    knn_cari = NearestNeighbors(n_neighbors=min(jumlah_mirip + 1, len(df)))
    knn_cari.fit(vektor_data)

    idx_acuan = opsi_df.loc[opsi_df["Label_Perangkat"] == pilihan_label, "index"].iloc[0]
    _, indeks_tetangga = knn_cari.kneighbors(vektor_data[idx_acuan:idx_acuan + 1])

    idx_hasil = [i for i in indeks_tetangga[0] if i != idx_acuan][:jumlah_mirip]

    mirip_df = df.iloc[idx_hasil][kolom_tampil].copy()
    mirip_df["Harga_Rp"] = mirip_df["Harga_Rp"].apply(format_rp)
    st.dataframe(mirip_df, use_container_width=True, hide_index=True)

    # ------------------------------------------
    # TINGKAT KEPENTINGAN FITUR (RANDOM FOREST)
    # ------------------------------------------
    st.divider()
    st.subheader("🌲 Fitur Paling Berpengaruh pada Kelas Harga (Random Forest)")
    st.caption(f"Menunjukkan seberapa besar tiap spesifikasi memengaruhi penentuan `Kelas_Harga` pada dataset {jenis}.")

    penting_df = hitung_pentingnya_fitur(X_spek, df["Kelas_Harga"], num_spek, cat_spek, n_estimators=100)
    col_rf1, col_rf2 = st.columns([2, 1])
    with col_rf1:
        st.bar_chart(penting_df.set_index("Fitur")["Persentase (%)"])
    with col_rf2:
        st.dataframe(penting_df[["Fitur", "Persentase (%)"]], use_container_width=True, hide_index=True)

# ==========================================
# TAB 2: KLASIFIKASI k-NN & RANDOM FOREST
# ==========================================
with tab2:
    X = df.drop(columns=buang)
    y = df["Kelas_Harga"]

    kolom_num = X.select_dtypes(include="number").columns.tolist()
    kolom_cat = X.select_dtypes(exclude="number").columns.tolist()

    preproses = ColumnTransformer([
        ("num", StandardScaler(), kolom_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), kolom_cat)
    ])

    c1, c2 = st.columns(2)
    k_val = c1.slider("Nilai k (k-NN)", 1, 15, 5)
    n_pohon = c2.slider("Jumlah Pohon (Random Forest)", 50, 200, 100, 50)

    model_knn = Pipeline([("preproses", preproses), ("model", KNeighborsClassifier(n_neighbors=k_val))])
    model_rf = Pipeline([("preproses", preproses), ("model", RandomForestClassifier(n_estimators=n_pohon, random_state=42))])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model_knn.fit(X_train, y_train)
    model_rf.fit(X_train, y_train)

    st.subheader("Akurasi Model")
    m1, m2 = st.columns(2)
    m1.metric("Akurasi k-NN", f"{accuracy_score(y_test, model_knn.predict(X_test))*100:.2f}%")
    m2.metric("Akurasi Random Forest", f"{accuracy_score(y_test, model_rf.predict(X_test))*100:.2f}%")

    st.divider()
    st.subheader("Prediksi Kelas Harga Baru")
    input_user = {}
    cols = st.columns(3)
    for i, col in enumerate(X.columns):
        with cols[i % 3]:
            if col in kolom_cat:
                input_user[col] = st.selectbox(col, sorted(df[col].unique()), key=f"pred_{col}")
            else:
                default_val = int(df[col].median()) if df[col].dtype == "int64" else float(df[col].median())
                input_user[col] = st.number_input(col, value=default_val, key=f"pred_{col}")

    if st.button("Prediksi Kelas Harga"):
        data_baru = pd.DataFrame([input_user])
        st.success(f"Prediksi k-NN: **{model_knn.predict(data_baru)[0]}**")
        st.success(f"Prediksi Random Forest: **{model_rf.predict(data_baru)[0]}**")
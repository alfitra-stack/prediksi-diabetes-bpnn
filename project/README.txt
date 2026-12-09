PREDIKSI DIABETES - BPNN (Pima Indians Diabetes)

Cara menjalankan (buka terminal di folder ini):
  1. pip install -r requirements.txt
  2. python train_experiments.py     (opsional: melatih ulang model, tabel, dan gambar)
  3. streamlit run app.py            (membuka aplikasi di http://localhost:8501)

Isi folder:
  app.py                 aplikasi Streamlit (6 tab)
  .streamlit/config.toml tema tampilan
  train_experiments.py   kode eksperimen (preprocessing, 5 BPNN, Logistic Regression, Random Forest)
  data/diabetes.csv      dataset
  models/                model BPNN terbaik + metadata
  results/, figures/     tabel dan grafik hasil eksperimen
  laporan/               laporan Word (Bab I-V)

Catatan: aplikasi hanya alat bantu skrining untuk pembelajaran, bukan diagnosis medis.

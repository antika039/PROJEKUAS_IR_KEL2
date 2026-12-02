# Job Information Retrieval (UAS Sistem Temu Kembali Informasi)

Sistem pencarian lowongan pekerjaan dengan tiga model: **Boolean Retrieval**, **Vector Space Model (TF-IDF + Cosine Similarity)**, dan **BM25** (eksperimen tambahan).

**Kelompok 3**
1. Dini Antika (2310511027)
2. Chintiya Naqa Husniyyah (2310511007)
3. Kalyca Nazhifa Salwa (2310511014)

## Dataset
- Sumber: [azrai99/job-dataset](https://huggingface.co/datasets/azrai99/job-dataset) di Hugging Face (lowongan JobStreet Malaysia, berbahasa Inggris, sekitar 59 ribu data).
- Yang dipakai: subset **500 dokumen** (300 bidang ICT + 200 bidang lain), diambil acak dengan `seed = 42` supaya bisa direproduksi.
- Teks dokumen = `job_title` + `role` + `descriptions`.

## Isi folder
| File | Fungsi |
|---|---|
| `UAS_IR_Job_Retrieval_v2.ipynb` | Notebook utama (Google Colab): dataset, preprocessing, index, model, qrels, evaluasi, eksperimen |
| `ir_core.py` | Modul inti (sama dengan sel core engine di notebook), dipakai `app.py` |
| `app.py` | Antarmuka Streamlit |
| `job_subset_500.csv` | Dataset subset (dibuat oleh notebook bagian 2) |
| `qrels_pool.csv`, `qrels_judged.csv` | Dokumen pool dan penilaian relevansi manual |
| `queries.json` | 10 query uji (dibuat oleh notebook bagian 11) |
| `requirements.txt` | Daftar dependensi |

## Cara menjalankan

### A. Notebook (Google Colab)
1. Upload `UAS_IR_Job_Retrieval_v2.ipynb` ke Colab (File > Upload notebook).
2. Jalankan sel dari atas ke bawah. Bagian 7 meminta `qrels_judged.csv` (hasil penilaian manual).
3. Bagian 11 membuat `queries.json` dan `berkas_pengumpulan.zip`.

### B. Aplikasi Streamlit (lokal)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Taruh `ir_core.py`, `app.py`, `job_subset_500.csv`, `qrels_judged.csv`, dan `queries.json` dalam satu folder. Hanya `ir_core.py` dan `job_subset_500.csv` yang wajib; dua file lainnya mengaktifkan info relevansi dan tab Evaluasi.

Fitur aplikasi: kolom query, tombol Search, pilihan metode (VSM, BM25, Boolean), pilihan Top-5/Top-10, daftar hasil dengan ranking dan skor, term yang cocok, status relevansi untuk query uji, rincian perhitungan TF-IDF dan Cosine, serta tab Evaluasi.

## Contoh query
| Metode | Query |
|---|---|
| VSM / BM25 | `python developer django` |
| VSM / BM25 | `data analyst sql` |
| VSM / BM25 | `penetration tester security` |
| Boolean | `python AND (django OR flask) AND NOT intern` |
| Boolean | `network AND engineer` |

Sepuluh query uji lengkap ada di notebook bagian 7 dan `queries.json`.

## Ringkasan implementasi
- **Preprocessing:** case folding, normalisasi istilah teknis (`c++`, `c#`, `.net`, `node.js`), tokenisasi, stopword removal, stemming Porter.
- **Inverted index:** dictionary + postings list (term -> doc_id + tf), df, idf, panjang dokumen.
- **TF-IDF:** `w = (1 + log10 tf) x log10(N / df)`; kemiripan dengan Cosine Similarity.
- **BM25:** `k1 = 1.2`, `b = 0.75`.
- **Ranking:** urut skor menurun; tie-breaking dengan `doc_id` terkecil lebih dulu.
- **Evaluasi:** Precision@5, Precision@10, Recall@10, AP/MAP, MRR; relevansi dinilai manual dengan teknik pooling.

## Keterbatasan
- Penilaian relevansi memakai pooling (Top-20 dari tiap model), dokumen di luar pool dianggap tidak relevan, sehingga Recall@10 berupa perkiraan.
- Hanya 10 query uji dan beberapa query punya sedikit dokumen relevan.
- Pencocokan berbasis kata, belum memahami makna (sinonim atau konteks).

## Pengungkapan penggunaan AI
Kerangka awal kode, notebook, dan antarmuka dibuat dengan bantuan Claude (Anthropic). Seluruh kode sudah kami jalankan dan periksa, dan setiap anggota bertanggung jawab memahami bagian yang dikerjakannya.

## Pembagian tugas
- Anggota 1: pengumpulan data, preprocessing, qrels
- Anggota 2: core engine (index, Boolean, TF-IDF, BM25, evaluasi)
- Anggota 3: antarmuka Streamlit dan visualisasi evaluasi
- Bersama: laporan, slide, video demo

*(Sesuaikan nama dan pembagian tugas dengan kondisi sebenarnya.)*

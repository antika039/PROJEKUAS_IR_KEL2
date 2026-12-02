"""
app.py - Antarmuka Streamlit untuk Job Information Retrieval (UAS Sistem Temu Kembali Informasi)
Jalankan:  streamlit run app.py
Berkas yang dibutuhkan di folder yang sama:
  ir_core.py, job_subset_500.csv  (wajib)
  qrels_judged.csv, queries.json  (opsional: untuk info relevansi dan tab evaluasi)
"""
import json
import os

import pandas as pd
import streamlit as st

from ir_core import InvertedIndex, evaluate, preprocess

DATA_CSV, QRELS_CSV, QUERIES_JSON = "job_subset_500.csv", "qrels_judged.csv", "queries.json"

st.set_page_config(page_title="Job IR", page_icon="🔎", layout="wide")
st.title("🔎 Sistem Temu Kembali Lowongan Pekerjaan")
st.caption("Boolean Retrieval, VSM (TF-IDF + Cosine), dan BM25 | Dataset: JobStreet Job Postings (azrai99/job-dataset)")

if not os.path.exists(DATA_CSV):
    st.error(f"File {DATA_CSV} tidak ditemukan. Jalankan notebook sampai bagian 2 lalu taruh file CSV di folder yang sama dengan app.py.")
    st.stop()


@st.cache_resource
def load_index():
    df = pd.read_csv(DATA_CSV)
    docs = [{"id": int(r.job_id),
             "text": f"{r.job_title} {r.role if isinstance(r.role, str) else ''} {r.descriptions}",
             "title": r.job_title, "company": r.company, "location": r.location,
             "category": r.category, "desc": str(r.descriptions)}
            for r in df.itertuples()]
    return InvertedIndex(docs)


@st.cache_data
def load_queries():
    if os.path.exists(QUERIES_JSON):
        return json.load(open(QUERIES_JSON, encoding="utf-8"))
    return {}


@st.cache_data
def load_qrels():
    """Return (judged: {qid: {doc_id: 0/1}}, qrels: {qid: set relevan})"""
    if not os.path.exists(QRELS_CSV):
        return {}, {}
    j = pd.read_csv(QRELS_CSV)
    j = j[j["relevant"].isin([0, 1])]
    judged = {q: dict(zip(g["doc_id"].astype(int), g["relevant"].astype(int))) for q, g in j.groupby("query_id")}
    qrels = {q: {d for d, r in v.items() if r == 1} for q, v in judged.items()}
    return judged, qrels


ix = load_index()
QUERIES = load_queries()
JUDGED, QRELS = load_qrels()
QID_BY_TEXT = {}
for qid, v in QUERIES.items():
    QID_BY_TEXT[v["nl"].lower().strip()] = qid
    QID_BY_TEXT[v["bool"].lower().strip()] = qid

tab_cari, tab_eval = st.tabs(["Pencarian", "Evaluasi"])

# ------------------------------------------------------------------ PENCARIAN
with tab_cari:
    with st.sidebar:
        st.header("Pengaturan")
        metode = st.radio("Metode pencarian", ["VSM TF-IDF (Cosine)", "BM25", "Boolean"])
        k = st.radio("Jumlah hasil (Top-k)", [5, 10], horizontal=True)
        if metode == "Boolean":
            st.caption("Operator: AND, OR, NOT, dan kurung. Contoh: python AND (django OR flask) AND NOT intern")
        contoh_opsi = ["(ketik sendiri)"]
        contoh_map = {}
        for qid, v in QUERIES.items():
            teks = v["bool"] if metode == "Boolean" else v["nl"]
            contoh_opsi.append(f"{qid}: {teks}"); contoh_map[f"{qid}: {teks}"] = teks
        contoh = st.selectbox("Contoh query", contoh_opsi)

    awal = contoh_map.get(contoh, "")
    query = st.text_input("Masukkan query", value=awal, key=f"q_{metode}_{contoh}",
                          placeholder="contoh: junior python developer django")
    cari = st.button("Search", type="primary")

    if cari and query.strip():
        qid = QID_BY_TEXT.get(query.lower().strip())
        q_terms = set(preprocess(query))
        try:
            if metode == "Boolean":
                ids = ix.boolean_search(query)
                total = len(ids)
                hasil = [(i + 1, d, None) for i, d in enumerate(ids[:k])]
            else:
                fn = ix.vsm_search if metode.startswith("VSM") else ix.bm25_search
                hasil = fn(query, k)
                total = len(ix.candidates(q_terms))
        except Exception as e:
            st.error(f"Query tidak valid: {e}")
            st.stop()

        if not hasil:
            st.warning("Tidak ada dokumen yang cocok dengan query ini.")
        else:
            if metode == "Boolean":
                st.info(f"{total} dokumen memenuhi kondisi Boolean. Boolean tidak berperingkat, jadi {len(hasil)} hasil pertama ditampilkan menurut doc_id.")
            else:
                st.info(f"{total} dokumen kandidat (memuat minimal satu term query). Ditampilkan Top-{k} menurut skor; skor sama diurutkan menurut doc_id.")
            if qid is None:
                st.caption("Query ini bukan bagian dari 10 query uji, jadi status relevansi tidak tersedia.")

            rows = []
            for r, d, s in hasil:
                cocok = [t for t in sorted(q_terms) if d in ix.postings.get(t, {})]
                if qid is None or qid not in JUDGED:
                    rel = "-"
                elif d in JUDGED[qid]:
                    rel = "Relevan" if JUDGED[qid][d] == 1 else "Tidak relevan"
                else:
                    rel = "Belum dinilai"
                rows.append({"Rank": r, "Skor": None if s is None else round(s, 4), "ID": d,
                             "Judul": ix.docs[d]["title"], "Perusahaan": ix.docs[d]["company"],
                             "Lokasi": ix.docs[d]["location"], "Term cocok": ", ".join(cocok), "Relevansi": rel})
            st.dataframe(pd.DataFrame(rows), hide_index=True)

            for r, d, s in hasil:
                with st.expander(f"#{r}  {ix.docs[d]['title']} ({ix.docs[d]['company']})"):
                    st.write(ix.docs[d]["desc"][:800] + ("..." if len(ix.docs[d]["desc"]) > 800 else ""))
                    if metode.startswith("VSM"):
                        baris, ringkas = ix.explain_vsm(query, d)
                        st.markdown("**Rincian perhitungan TF-IDF dan Cosine**")
                        st.dataframe(pd.DataFrame(baris), hide_index=True)
                        st.caption(f"dot = {ringkas['dot']:.4f} | |q| = {ringkas['norm_q']:.4f} | |d| = {ringkas['norm_d']:.4f} | cosine = {ringkas['cosine']:.4f}")
    elif cari:
        st.warning("Isi query terlebih dahulu.")

# ------------------------------------------------------------------ EVALUASI
with tab_eval:
    st.subheader("Evaluasi pada 10 query uji")
    if not QUERIES or not QRELS:
        st.info("Butuh qrels_judged.csv dan queries.json (dibuat oleh notebook bagian 7 dan 11).")
    else:
        nl = {q: v["nl"] for q, v in QUERIES.items()}
        ringkas, per = {}, {}
        for nama, fn in (("VSM TF-IDF", ix.vsm_search), ("BM25", ix.bm25_search)):
            pq, sm = evaluate(lambda q, kk, fn=fn: fn(q, kk), nl, QRELS)
            ringkas[nama], per[nama] = sm, pq
        st.markdown("**Rata-rata semua query**")
        st.dataframe(pd.DataFrame(ringkas).round(3))
        pilih = st.selectbox("Lihat per query", list(per.keys()))
        st.dataframe(pd.DataFrame(per[pilih]).T.round(3))
        st.caption("Relevansi dinilai manual dengan teknik pooling; dokumen di luar pool dianggap tidak relevan, jadi Recall@10 berupa perkiraan.")

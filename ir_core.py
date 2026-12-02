"""
ir_core.py - Core engine UAS Sistem Temu Kembali Informasi (Job IR)
Isi: preprocessing, inverted index, Boolean, VSM TF-IDF + Cosine, BM25, evaluasi.
Hanya butuh: nltk (untuk PorterStemmer). Tidak perlu download corpus nltk.
"""
import math
import re
from collections import defaultdict

from nltk.stem import PorterStemmer

# ---------------------------------------------------------------- PREPROCESSING
_stemmer = PorterStemmer()

# Istilah teknis yang rusak kalau dibersihkan biasa (c++, c#, .net, node.js)
TECH_MAP = {
    r"c\+\+": " cpp ",
    r"c#": " csharp ",
    r"\.net\b": " dotnet ",
    r"node\.js": " nodejs ",
    r"react\.js": " reactjs ",
    r"vue\.js": " vuejs ",
    r"\bui/ux\b": " ui ux ",
    r"\bci/cd\b": " ci cd ",
}

TECH_TOKENS = {"cpp", "csharp", "dotnet", "nodejs", "reactjs", "vuejs"}  # tidak di-stem

# Stopword Inggris (dibuat manual, istilah kerja seperti "data", "senior" TIDAK dibuang)
STOPWORDS = set("""
a an and are as at be been but by for from has have he her his i in is it its of on or our
she that the their them they this to was we were will with you your who whom which what when
where why how all any can could should would may might must shall do does did done not no nor
so than too very just also such into over under about above below up down out off again then
once here there these those both each few more most other some own same only able etc via per
within without including include includes etc using use used""".split())


def preprocess(text, stem=True, remove_stopwords=True):
    """Case folding -> normalisasi istilah teknis -> tokenisasi -> stopword -> stemming."""
    text = str(text).lower()                                   # 1. case folding
    for pattern, repl in TECH_MAP.items():                     # 2. normalisasi istilah teknis
        text = re.sub(pattern, repl, text)
    tokens = re.findall(r"[a-z0-9]+", text)                    # 3. tokenisasi
    if remove_stopwords:                                       # 4. stopword removal
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    if stem:                                                   # 5. stemming
        tokens = [t if t in TECH_TOKENS else _stemmer.stem(t) for t in tokens]
    return tokens


# ---------------------------------------------------------------- INVERTED INDEX
class InvertedIndex:
    """
    docs: list of dict, minimal {"id": ..., "text": "..."} (boleh tambah "title", dll).
    """

    def __init__(self, docs):
        self.docs = {d["id"]: d for d in docs}
        self.doc_ids = sorted(self.docs)
        self.N = len(self.doc_ids)

        self.postings = defaultdict(dict)   # term -> {doc_id: tf}
        self.doc_len = {}                   # doc_id -> jumlah token
        for d in docs:
            tokens = preprocess(d["text"])
            self.doc_len[d["id"]] = len(tokens)
            tf = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            for t, f in tf.items():
                self.postings[t][d["id"]] = f

        self.df = {t: len(p) for t, p in self.postings.items()}
        self.avgdl = sum(self.doc_len.values()) / max(self.N, 1)
        self._build_vsm_weights()

    # ---- VSM
    def idf(self, term):
        """idf = log10(N / df)"""
        return math.log10(self.N / self.df[term]) if term in self.df else 0.0

    @staticmethod
    def tf_weight(tf):
        """sublinear tf: 1 + log10(tf)"""
        return 1 + math.log10(tf) if tf > 0 else 0.0

    def _build_vsm_weights(self):
        sq = defaultdict(float)
        for t, plist in self.postings.items():
            idf = self.idf(t)
            for d, f in plist.items():
                sq[d] += (self.tf_weight(f) * idf) ** 2
        self.doc_norm = {d: math.sqrt(v) for d, v in sq.items()}

    # ---- Candidate retrieval lewat index (tanpa scan semua dokumen)
    def candidates(self, q_terms):
        cand = set()
        for t in set(q_terms):
            cand.update(self.postings.get(t, {}).keys())
        return cand

    # ================================================================ BOOLEAN
    def boolean_search(self, query):
        """
        Query: AND, OR, NOT (huruf besar) dan kurung. Contoh:
          "python AND (django OR flask) AND NOT intern"
        Tanpa operator di antara dua kata = AND.
        Mengembalikan list doc_id terurut.
        """
        toks = re.findall(r"\(|\)|[^\s()]+", query)
        # sisipkan AND implisit
        out = []
        for i, t in enumerate(toks):
            out.append(t)
            if i + 1 < len(toks):
                a, b = t, toks[i + 1]
                a_end = a not in ("AND", "OR", "NOT", "(")
                b_start = b not in ("AND", "OR", ")")
                if a_end and b_start:
                    out.append("AND")
        self._bt, self._bi = out, 0
        result = self._parse_or()
        return sorted(result)

    def _peek(self):
        return self._bt[self._bi] if self._bi < len(self._bt) else None

    def _next(self):
        t = self._peek()
        self._bi += 1
        return t

    def _parse_or(self):
        left = self._parse_and()
        while self._peek() == "OR":
            self._next()
            left = left | self._parse_and()
        return left

    def _parse_and(self):
        left = self._parse_not()
        while self._peek() == "AND":
            self._next()
            left = left & self._parse_not()
        return left

    def _parse_not(self):
        if self._peek() == "NOT":
            self._next()
            return set(self.doc_ids) - self._parse_not()
        return self._parse_atom()

    def _parse_atom(self):
        t = self._next()
        if t == "(":
            res = self._parse_or()
            self._next()  # ")"
            return res
        if t is None:
            return set()
        terms = preprocess(t)          # satu kata bisa jadi 0 / >1 token
        if not terms:
            return set(self.doc_ids)   # stopword -> tidak membatasi
        res = None
        for term in terms:
            s = set(self.postings.get(term, {}).keys())
            res = s if res is None else (res & s)
        return res

    # ================================================================ VSM
    def vsm_search(self, query, k=10):
        """TF-IDF + Cosine Similarity. Return list (rank, doc_id, score)."""
        q_tokens = preprocess(query)
        q_tf = defaultdict(int)
        for t in q_tokens:
            q_tf[t] += 1
        q_w = {t: self.tf_weight(f) * self.idf(t) for t, f in q_tf.items() if t in self.df}
        q_norm = math.sqrt(sum(w * w for w in q_w.values()))
        if q_norm == 0:
            return []

        scores = defaultdict(float)
        for t, wq in q_w.items():                       # hanya lewat postings list
            idf = self.idf(t)
            for d, f in self.postings[t].items():
                scores[d] += wq * (self.tf_weight(f) * idf)
        for d in scores:
            scores[d] /= (q_norm * self.doc_norm[d])
        return self._rank(scores, k)

    # ================================================================ BM25
    def bm25_search(self, query, k=10, k1=1.2, b=0.75):
        q_tokens = preprocess(query)
        scores = defaultdict(float)
        for t in set(q_tokens):
            if t not in self.df:
                continue
            df = self.df[t]
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for d, f in self.postings[t].items():
                norm = f + k1 * (1 - b + b * self.doc_len[d] / self.avgdl)
                scores[d] += idf * f * (k1 + 1) / norm
        return self._rank(scores, k)

    # ================================================================ RANKING
    @staticmethod
    def _rank(scores, k):
        """Urut skor menurun. Tie-breaking: doc_id lebih kecil dulu (deterministik)."""
        ordered = sorted(scores.items(), key=lambda x: (-round(x[1], 10), x[0]))
        return [(i + 1, d, s) for i, (d, s) in enumerate(ordered[:k])]

    # ================================================================ PERHITUNGAN MANUAL
    def explain_vsm(self, query, doc_id):
        """Tabel rincian TF-IDF + cosine untuk 1 dokumen (bahan contoh perhitungan manual)."""
        q_tf = defaultdict(int)
        for t in preprocess(query):
            q_tf[t] += 1
        rows, dot, qn2 = [], 0.0, 0.0
        for t, fq in q_tf.items():
            fd = self.postings.get(t, {}).get(doc_id, 0)
            idf = self.idf(t)
            wq = self.tf_weight(fq) * idf
            wd = self.tf_weight(fd) * idf
            qn2 += wq * wq
            dot += wq * wd
            rows.append(dict(term=t, tf_q=fq, tf_d=fd, df=self.df.get(t, 0),
                             idf=round(idf, 4), w_q=round(wq, 4), w_d=round(wd, 4),
                             w_q_x_w_d=round(wq * wd, 4)))
        qn, dn = math.sqrt(qn2), self.doc_norm.get(doc_id, 0)
        cos = dot / (qn * dn) if qn and dn else 0.0
        return rows, {"dot": dot, "norm_q": qn, "norm_d": dn, "cosine": cos}


# ---------------------------------------------------------------- EVALUASI
def precision_at_k(ranked_ids, relevant, k):
    return sum(1 for d in ranked_ids[:k] if d in relevant) / k


def recall_at_k(ranked_ids, relevant, k):
    if not relevant:
        return 0.0
    return sum(1 for d in ranked_ids[:k] if d in relevant) / len(relevant)


def average_precision(ranked_ids, relevant, k=None):
    ranked = ranked_ids[:k] if k else ranked_ids
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked_ids, relevant):
    for i, d in enumerate(ranked_ids, 1):
        if d in relevant:
            return 1 / i
    return 0.0


def evaluate(search_fn, queries, qrels, k_list=(5, 10), depth=100):
    """
    search_fn(query, k) -> list (rank, doc_id, score)
    queries: {"Q1": "python developer", ...}
    qrels:   {"Q1": {id1, id2, ...}, ...}   (set doc_id relevan)
    """
    per_query, agg = {}, defaultdict(list)
    for qid, q in queries.items():
        ranked = [d for _, d, _ in search_fn(q, depth)]
        rel = set(qrels[qid])
        row = {}
        for k in k_list:
            row[f"P@{k}"] = precision_at_k(ranked, rel, k)
        row["R@10"] = recall_at_k(ranked, rel, 10)
        row["AP"] = average_precision(ranked, rel, depth)
        row["RR"] = reciprocal_rank(ranked, rel)
        per_query[qid] = row
        for m, v in row.items():
            agg[m].append(v)
    summary = {m: sum(v) / len(v) for m, v in agg.items()}
    summary["MAP"] = summary.pop("AP")
    summary["MRR"] = summary.pop("RR")
    return per_query, summary


def boolean_metrics(result_ids, relevant):
    """Boolean tidak berperingkat -> precision/recall untuk himpunan hasil."""
    rs, rel = set(result_ids), set(relevant)
    tp = len(rs & rel)
    return dict(retrieved=len(rs),
                precision=tp / len(rs) if rs else 0.0,
                recall=tp / len(rel) if rel else 0.0)

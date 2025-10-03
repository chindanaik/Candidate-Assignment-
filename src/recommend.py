import numpy as np
import pandas as pd
from typing import List, Optional, Dict
from sklearn.preprocessing import MultiLabelBinarizer
from rapidfuzz import process as rf_process
from data_preprocessing import load_data, preprocess_data, _clean_text, _apply_synonym

DATA_PATH = "F:/symptom_recommender/data/symptoms.csv"

_df = preprocess_data(load_data(DATA_PATH))  

_mlb = MultiLabelBinarizer()
X = _mlb.fit_transform(_df["symptom_list"])
_symptom_names = _mlb.classes_
co_matrix = np.dot(X.T, X).astype(np.float32)
co_df = pd.DataFrame(co_matrix, index=_symptom_names, columns=_symptom_names)

def _clean_list(lst: List[str]) -> List[str]:
    out, seen = [], set()
    for s in lst:
        c = _clean_text(str(s))
        if c and c not in seen:
            out.append(c)
            seen.add(c)
    return out

def _age_bucket(age: Optional[int]) -> Optional[str]:
    if age is None:
        return None
    try:
        a = int(age)
    except Exception:
        return None
    if a < 0:   return None
    if a <= 12: return "0-12"
    if a <= 18: return "13-18"
    if a <= 35: return "19-35"
    if a <= 60: return "36-60"
    return "60+"

def _canonicalize_inputs(inputs: List[str], vocab: List[str], score_cutoff: int = 82) -> List[str]:
    out, seen = [], set()
    for s in inputs:
        t = _apply_synonym(_clean_text(str(s)))
        if not t:
            continue
        if t in vocab:
            cand = t
        else:
            m = rf_process.extractOne(t, vocab, score_cutoff=score_cutoff)
            cand = m[0] if m else t
        if cand not in seen:
            out.append(cand)
            seen.add(cand)
    return out

def recommend_symptoms(input_symptoms: List[str], top_k: int = 5, gender: Optional[str] = None, age: Optional[int] = None) -> List[str]:
    vocab = co_df.columns.tolist()
    cleaned_inputs = _canonicalize_inputs(input_symptoms, vocab, score_cutoff=82)
    valid = [s for s in cleaned_inputs if s in vocab]
    if not valid:
        return []


def _build_priors(df: pd.DataFrame) -> Dict[str, Dict[str, pd.Series]]:
    exp = df[["gender", "age", "symptom_list"]].explode("symptom_list").dropna()
    exp = exp.rename(columns={"symptom_list": "symptom"})
    exp["symptom"] = exp["symptom"].map(_clean_text)
    exp = exp[exp["symptom"].astype(bool)]
    exp["age_bucket"] = exp["age"].apply(_age_bucket)

    V = len(co_df.index)
    alpha = 1.0

    overall_counts = exp.groupby("symptom").size()
    overall_total = float(overall_counts.sum())
    overall_prob = (overall_counts + alpha) / (overall_total + alpha * V)

    gender_weights: Dict[str, pd.Series] = {}
    for g, sub in exp.groupby("gender", dropna=True):
        gc = sub.groupby("symptom").size()
        gtot = float(gc.sum())
        g_prob = (gc.add(alpha, fill_value=0)) / (gtot + alpha * V)
        w = (g_prob / overall_prob).reindex(co_df.index).fillna(1.0).clip(0.5, 2.0)
        gender_weights[str(g).strip().lower()] = w

    age_weights: Dict[str, pd.Series] = {}
    for ab, sub in exp.groupby("age_bucket", dropna=True):
        ac = sub.groupby("symptom").size()
        atot = float(ac.sum())
        a_prob = (ac.add(alpha, fill_value=0)) / (atot + alpha * V)
        w = (a_prob / overall_prob).reindex(co_df.index).fillna(1.0).clip(0.5, 2.0)
        age_weights[str(ab)] = w

    return {"gender": gender_weights, "age": age_weights}

_PRIORS = _build_priors(_df)  

def get_all_symptoms() -> List[str]:
    return sorted(co_df.columns.tolist())

def suggest_symptoms(query: str, top_n: int = 12, score_cutoff: int = 50) -> List[str]:

    q_raw = _clean_text(query)
    if not q_raw:
        return []
    q_norm = _apply_synonym(q_raw)

    vocab = co_df.columns.tolist()

    substr_hits = [s for s in vocab if q_raw in s]
    if q_norm != q_raw:
        substr_hits += [s for s in vocab if q_norm in s]

    fuzzy_hits = [m[0] for m in rf_process.extract(q_raw, vocab, limit=top_n, score_cutoff=score_cutoff)]
    if q_norm != q_raw:
        fuzzy_hits += [m[0] for m in rf_process.extract(q_norm, vocab, limit=top_n, score_cutoff=score_cutoff)]

    out, seen = [], set()
    for s in substr_hits + fuzzy_hits:
        if s not in seen:
            out.append(s)
            seen.add(s)
        if len(out) >= top_n:
            break
    return out

def recommend_symptoms(
    input_symptoms: List[str],
    top_k: int = 5,
    gender: Optional[str] = None,
    age: Optional[int] = None,
) -> List[str]:
    vocab = co_df.columns.tolist()
    cleaned_inputs = _canonicalize_inputs(input_symptoms, vocab, score_cutoff=82)
    valid = [s for s in cleaned_inputs if s in vocab]
    if not valid:
        return []

    scores = co_df[valid].sum(axis=1)

    if gender is not None:
        gkey = str(gender).strip().lower()
        if gkey in _PRIORS["gender"]:
            scores = scores * _PRIORS["gender"][gkey]

    ab = _age_bucket(age)
    if ab is not None and ab in _PRIORS["age"]:
        scores = scores * _PRIORS["age"][ab]

    for s in valid:
        if s in scores.index:
            scores.loc[s] = 0.0

    recs = scores.sort_values(ascending=False).head(top_k).index.tolist()
    return recs



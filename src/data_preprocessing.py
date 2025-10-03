import re
import pandas as pd
from typing import List, Set, Dict
from rapidfuzz import process as rf_process

SYMPTOM_SYNONYMS: Dict[str, str] = {
    "ท้องแสบ": "แสบท้อง",
    "ปวดท้องแสบ": "แสบท้อง",
    "ขาปวด": "ปวดขา",
    "เจ็บท้อง": "ปวดท้อง",
    "น้ำมูก": "น้ำมูกไหล",
    "ไอเจ็บคอ": "เจ็บคอ",
    # สามารถเพิ่ม case ที่เจอบ่อย ๆ 
}

def _apply_synonym(s: str) -> str:
    return SYMPTOM_SYNONYMS.get(s, s)

_ZW = "\u200b\u200c\u200d\uFEFF" 

def _clean_text(s: str) -> str:
    if s is None:
        return ""
    for z in _ZW:
        s = s.replace(z, "")
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s or "")

def _normalize_delimiters(raw: str) -> str:
    s = str(raw)
    s = re.sub(r"(^|\n)\s*-\s*", r"\1", s)  
    s = (
        s.replace("\t", ",")
         .replace("\n", ",")
         .replace(";", ",")
         .replace("、", ",")
         .replace("，", ",")
         .replace("/", ",")
    )
    s = re.sub(r",\s*,+", ",", s)   
    s = re.sub(r"\s*,\s*", ",", s)  
    s = re.sub(r",+$", "", s)       
    return s

def _initial_split_terms(raw: str) -> List[str]:
    s = _normalize_delimiters(raw)
    parts = s.split(",")
    out, seen = [], set()
    for p in parts:
        t = _clean_text(p)
        if t:
            t = _apply_synonym(t)  
        if t and t not in seen:
            out.append(t)
            seen.add(t)
    return out

def build_vocab(df: pd.DataFrame) -> List[str]:
    vocab: Set[str] = set()
    for x in df["search_term"]:
        for t in _initial_split_terms(x):
            vocab.add(t)
    return sorted(vocab)

def _segment_one_token(token: str, vocab_list: List[str]) -> List[str]:
    token_clean = _clean_text(token)
    s = _compact(token_clean)
    if not s:
        return []

    c2o: Dict[str, Set[str]] = {}
    for v in vocab_list:
        cv = _compact(v)
        if cv:
            c2o.setdefault(cv, set()).add(v)

    n = len(s)
    dp: List[List[str] | None] = [None] * (n + 1)
    dp[0] = []

    for i in range(n):
        if dp[i] is None:
            continue
        for j in range(n, i, -1):
            piece = s[i:j]
            if piece in c2o:
                original = sorted(c2o[piece], key=len, reverse=True)[0]
                cand = dp[i] + [original]
                if dp[j] is None or len(cand) < len(dp[j]):
                    dp[j] = cand

    if dp[n] is not None and len(dp[n]) >= 2:
        return dp[n]
    return [token_clean] if token_clean else []

def _segment_list(raw_terms: List[str], vocab_list: List[str]) -> List[str]:
    out, seen = [], set()
    for t in raw_terms:
        parts = _segment_one_token(t, vocab_list)
        for p in parts:
            p = _apply_synonym(p)  
            if p and p not in seen:
                out.append(p)
                seen.add(p)
    return out

def _make_composite_map(vocab_list: List[str]) -> Dict[str, List[str]]:
    comp_map: Dict[str, List[str]] = {}
    for t in vocab_list:
        others = [x for x in vocab_list if x != t]
        seg = _segment_one_token(t, others)
        if len(seg) >= 2:
            comp_map[t] = seg
    return comp_map

def _expand_and_dedup_row_terms(raw_terms: List[str], comp_map: Dict[str, List[str]]) -> List[str]:
    out, seen = [], set()
    for t in raw_terms:
        t_clean = _apply_synonym(_clean_text(t))
        if t_clean in comp_map:
            parts = comp_map[t_clean]
            for p in parts:
                p = _apply_synonym(p)
                if p not in seen:
                    out.append(p)
                    seen.add(p)
        else:
            if t_clean and t_clean not in seen:
                out.append(t_clean)
                seen.add(t_clean)
    return out

def _canonicalize_with_fuzzy(symptoms: List[str], canon_vocab: List[str], score_cutoff: int = 82) -> List[str]:

    out, seen = [], set()
    for t in symptoms:
        s = _apply_synonym(_clean_text(t))
        if not s:
            continue
        if s in canon_vocab:
            cand = s
        else:
            match = rf_process.extractOne(s, canon_vocab, score_cutoff=score_cutoff)
            cand = match[0] if match else s
        if cand and cand not in seen:
            out.append(cand)
            seen.add(cand)
    return out

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["gender", "age", "search_term"]].copy()

    # 1) split เบื้องต้น + synonyms
    df["raw_terms"] = df["search_term"].apply(_initial_split_terms)

    # 2) preliminary vocab จากทุกแถวหลัง split
    prelim_vocab = build_vocab(df)

    # 3) composite map บน preliminary vocab
    comp_map = _make_composite_map(prelim_vocab)

    # 4) ขยายคำประกอบในแต่ละแถว + unique
    df["symptom_list"] = df["raw_terms"].apply(lambda lst: _expand_and_dedup_row_terms(lst, comp_map))

    # 5) segment อีกชั้นด้วย vocab ทั้งไฟล์
    df["symptom_list"] = df["symptom_list"].apply(lambda lst: _segment_list(lst, prelim_vocab))

    # สร้าง canonical vocab (รวมจากทุกแถวหลัง segment) เพื่อใช้ fuzzy ให้เป็นเซตมาตรฐาน
    all_terms = set()
    for lst in df["symptom_list"]:
        for t in lst:
            all_terms.add(_apply_synonym(_clean_text(t)))
    canonical_vocab = sorted(all_terms)

    # 6) canonicalization (synonyms + fuzzy) -> เพื่อให้รูปแบบคำสม่ำเสมอ
    df["symptom_list"] = df["symptom_list"].apply(lambda lst: _canonicalize_with_fuzzy(lst, canonical_vocab, score_cutoff=82))

    df = df[df["symptom_list"].map(len) > 0].reset_index(drop=True)

    return df[["gender", "age", "symptom_list"]]


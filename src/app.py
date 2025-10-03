import streamlit as st
import requests

API_BASE = "http://127.0.0.1:8001"  

st.set_page_config(page_title="Symptom Recommender", layout="centered")
st.title("🩺 ตัวช่วยเลือกอาการ")

if "selected_symptoms" not in st.session_state:
    st.session_state.selected_symptoms = []
if "symptom_query" not in st.session_state:
    st.session_state.symptom_query = ""
if "gender_value" not in st.session_state:
    st.session_state.gender_value = None
if "age_value" not in st.session_state:
    st.session_state.age_value = None

def add_symptom_from_input():
    q = st.session_state.symptom_query.strip()
    if q and q not in st.session_state.selected_symptoms:
        st.session_state.selected_symptoms.append(q)
    st.session_state.symptom_query = ""  # เคลียร์ช่องค้นหา

def add_symptom(sym: str):
    if sym and sym not in st.session_state.selected_symptoms:
        st.session_state.selected_symptoms.append(sym)

def remove_symptom(sym: str):
    st.session_state.selected_symptoms = [
        s for s in st.session_state.selected_symptoms if s != sym
    ]
    st.rerun()

def fetch_recommendations(symptoms, top_k=12, gender=None, age=None):
    if not symptoms:
        return []
    payload = {"symptoms": symptoms, "top_k": top_k}
    if gender is not None:
        payload["gender"] = gender
    if age is not None:
        payload["age"] = age
    try:
        r = requests.post(f"{API_BASE}/recommend", json=payload, timeout=8)
        if r.status_code == 200:
            return r.json().get("recommended", [])
    except Exception:
        pass
    return []

def fetch_suggestions(query: str, limit: int = 12):
    q = (query or "").strip()
    if not q:
        return []
    try:
        r = requests.get(f"{API_BASE}/suggest", params={"q": q}, timeout=6)
        if r.status_code == 200:
            return r.json().get("suggestions", [])[:limit]
    except Exception:
        pass
    return []

with st.expander("🧑‍⚕️ ข้อมูลผู้ป่วย (ใส่เพื่อให้คำแนะนำตรงกลุ่มมากขึ้น)", expanded=True):
    c1, c2 = st.columns([1, 1])
    with c1:
        gender_label = st.selectbox(
            "เพศ",
            ["— ไม่ระบุ —", "ชาย (male)", "หญิง (female)", "อื่น ๆ (other)"],
            index=0,
            key="gender_display_center",
        )
        st.session_state.gender_value = {
            "— ไม่ระบุ —": None,
            "ชาย (male)": "male",
            "หญิง (female)": "female",
            "อื่น ๆ (other)": "other",
        }[gender_label]
    with c2:
        age_val = st.number_input(
            "อายุ (ปี) — ใส่ 0 ถ้าไม่ระบุ",
            min_value=0, max_value=120, step=1, value=0, key="age_input_center",
        )
        st.session_state.age_value = None if age_val == 0 else int(age_val)

st.write("พิมพ์อาการ แล้วเลือกจากปุ่มแนะนำ หรือกด Enter เพื่อเพิ่ม:")
st.text_input(
    "ค้นหา/เพิ่มอาการ",
    key="symptom_query",
    on_change=add_symptom_from_input,
    label_visibility="collapsed",
    placeholder="เช่น ไอ, น้ำมูกไหล, แสบท้อง ..."
)


query = st.session_state.symptom_query.strip()
if query:
    suggestions = fetch_suggestions(query, limit=12)
    suggestions = [s for s in suggestions if s not in st.session_state.selected_symptoms]
    if suggestions:
        st.caption("คำแนะนำที่ตรงกับสิ่งที่พิมพ์:")
        cols = st.columns(3)
        for i, s in enumerate(suggestions):
            with cols[i % 3]:
                if st.button(s, key=f"suggest_{s}"):
                    add_symptom(s)
                    st.session_state.symptom_query = ""
                    st.rerun()
    else:
        st.caption("ไม่มีคำแนะนำที่ตรง ลองสะกดใหม่ หรือกดปุ่มเพิ่มคำตามที่พิมพ์ด้านล่าง")


if query:
    if st.button(f"เพิ่ม \"{query}\"", key="add_raw_query"):
        add_symptom(query)
        st.session_state.symptom_query = ""
        st.rerun()

st.write("อาการที่เลือก:")
if st.session_state.selected_symptoms:
    cols = st.columns(4)
    for i, s in enumerate(st.session_state.selected_symptoms):
        with cols[i % 4]:
            if st.button(f"✕ {s}", key=f"rm_{s}"):
                remove_symptom(s)
else:
    st.caption("ยังไม่ได้เลือกอาการ")

st.divider()

recs = fetch_recommendations(
    st.session_state.selected_symptoms,
    top_k=12,
    gender=st.session_state.gender_value,
    age=st.session_state.age_value
)
st.write("อาการร่วมที่แนะนำ:")
if recs:
    cols = st.columns(4)
    for i, s in enumerate(recs):
        with cols[i % 4]:
            if st.button(f"+ {s}", key=f"add_{s}"):
                add_symptom(s)
                st.rerun()
else:
    st.caption("ยังไม่มีคำแนะนำ (กรุณาเพิ่มอาการอย่างน้อย 1 อย่าง)")

st.write("")
st.caption("กด ✕ เพื่อลบอาการที่เลือก")
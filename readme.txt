fastapi         # สำหรับสร้าง API
uvicorn         # ASGI server ใช้รัน FastAPI
pandas          # จัดการข้อมูลตาราง CSV
scikit-learn    # MultiLabelBinarizer และ preprocessing
requests        # client สำหรับเรียก API (test_api, app.py)
streamlit       # UI
rapidfuzz       # fuzzy matching
pydantic        # ใช้ใน FastAPI สำหรับ data validation


1. Problem Understanding

เราต้องการสร้างระบบ แนะนำอาการร่วม จากอาการที่ผู้ป่วยเลือกมา

ต้องรองรับทั้งภาษาไทยและอังกฤษ รวมถึงคำที่สะกดหลากหลาย เช่น "น้ำมูกไหลมีเสมหะ" และ "มีเสมหะน้ำมูกไหล"

2. Data Preprocessing

Clean text: ตัดช่องว่าง, ตัวอักษรพิเศษ, normalize case

Synonym mapping: รวมคำที่มีความหมายเดียวกัน เช่น "ท้องแสบ" → "แสบท้อง", "ขาปวด" → "ปวดขา"

Segmentation: แยกคำที่ติดกัน เช่น "มีเสมหะน้ำมูกไหล" → ["มีเสมหะ", "น้ำมูกไหล"]

Deduplication: ลบคำซ้ำ

3. Feature Representation

ใช้ MultiLabelBinarizer แปลงรายการอาการเป็น multi-hot encoding

สร้าง co-occurrence matrix = XᵀX เพื่อเก็บความถี่ของการเกิดร่วมกันของอาการแต่ละคู่

4. Recommender Logic

รับอาการที่ผู้ใช้เลือกมา → รวมคะแนน co-occurrence ของอาการอื่น ๆ

ตัดอาการที่ผู้ใช้กรอกออก

เรียงลำดับและคืนค่า Top-K

5. Demographic Weighting

ใช้ เพศ และ อายุ (bucket) เพื่อปรับน้ำหนักความน่าจะเป็นของอาการ
เช่น ผู้หญิงวัย 20–30 อาจมีโอกาสพบ "ตกขาวผิดปกติ" มากกว่า

คำนวณ prior probability ต่อเพศ/อายุ แล้วแปลงเป็น weight เพื่อคูณเข้ากับคะแนน

6. API Design

GET /symptoms → รายชื่ออาการทั้งหมด

GET /suggest?q=… → แนะนำคำที่ใกล้เคียงจาก substring + fuzzy + synonyms

POST /recommend → แนะนำอาการร่วม (รองรับ {gender, age, symptoms})

7. UI (Streamlit)

Search bar + ปุ่มอาการที่เลือก

Live suggestion จาก /suggest

ช่องกรอกเพศ/อายุ

แสดงอาการแนะนำที่สามารถกดเพิ่มเข้าไปได้
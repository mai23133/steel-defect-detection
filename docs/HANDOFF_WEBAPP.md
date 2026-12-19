# ส่งต่องาน Streamlit

แตก source.tar.gz ในโฟลเดอร์โครงการว่าง (หรือใช้ repository รุ่นส่งมอบ) แล้วรับ handoff/webapp.tar.gz จากทีม tuning ไฟล์นี้มี baseline checkpoint ที่เทรนจริง ทีมเว็บใช้พัฒนา upload, camera, ตารางผล, กรอบบนภาพ และดาวน์โหลดผลผ่าน src.predict ได้ทันที เลือกภาพตัวอย่างจากทีมข้อมูลที่อนุญาตให้ใช้ และเก็บ test split สำหรับการประเมินสุดท้าย

จาก root ของ checkout ใหม่ใช้ Fish ดังนี้

```fish
tar -xzf handoff/webapp.tar.gz
sha256sum experiments/baseline/weights/best.pt
uv venv --python 3.12 .venv
source .venv/bin/activate.fish
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
env STEEL_MODEL=baseline python -m streamlit run app.py
```

ตรวจ checksum กับ checkpoint_sha256 ใน reports/baseline_metrics.json เปิด URL ที่ terminal แสดง เลือก CPU แล้วลองภาพหนึ่งภาพ ตรวจว่า class, confidence และพิกัดใน JSON สอดคล้องกับกรอบบนภาพ ดูป้าย Baseline · YOLO26n · 50 epochs เพื่อยืนยันว่าใช้โมเดลที่รับมา ระบบอ่านไฟล์ภายในเครื่อง การทดสอบกล้องต้องให้สิทธิ์เบราว์เซอร์ ผล NO DEFECT DETECTED หมายถึงไม่มี detection ที่ผ่าน threshold

เมื่อทีม tuning ส่งโมเดลที่เลือกแล้ว วาง models/best.pt และ models/selection.json คู่กัน แล้วเปิดด้วย `python -m streamlit run app.py` ตามปกติ โหมด STEEL_PREVIEW=1 เดิมใช้ smoke checkpoint สำหรับทดสอบเท่านั้น การส่งมอบภายในทีมไม่ใช่การอนุญาตให้เผยแพร่ weights สาธารณะ ดู [ข้อกำหนด deployment](DEPLOYMENT.md)

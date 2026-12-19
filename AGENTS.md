ทำงานจาก root ด้วย Python 3.12 ใน .venv อ่าน README.md สำหรับลำดับคำสั่ง
src.validate_dataset อ่าน Roboflow export และเขียน local YAML กับรายงาน ห้ามแก้ต้นฉบับ
train ใช้ pretrained weights และ config จาก YAML ส่วน tune เลือกจาก validation แล้วส่งต่อให้ evaluate และ export
app ใช้ src.predict และ checkpoint ภายในเครื่อง ห้ามใช้บริการ training หรือ inference ของ Roboflow
รัน pytest บน CPU ห้ามเริ่ม full training, push หรือ deploy โดยไม่มีคำสั่งจากผู้ใช้ ห้ามสร้าง weights หรือ metrics สมมุติ
src.prepare_dataset รวมภาพตาม source token และภาพซ้ำก่อนแบ่ง split แล้วตรวจไฟล์จริงกับ manifest ใช้ training_data() ร่วมกันใน train/tune/evaluate รุ่นข้อมูลที่ใช้เทรนคือชื่อไดเรกทอรี prepared ไม่ใช่ hash ของ Roboflow export ตรวจ reports/prepared_dataset_summary.json และ reports/data_leakage_report.json ทุกครั้งที่ข้อมูลเปลี่ยน

Baseline 50 epochs เสร็จแล้ว ดู reports/baseline_report.md และ baseline_metrics.json ก่อนทำงาน อ่าน docs/HANDOFF_TUNING.md และ docs/HANDOFF_WEBAPP.md สำหรับ artifact ที่ต้องรับแยก
ใช้ src.tune --check-only เพื่อตรวจ baseline เดิมและ fingerprint โดยไม่เทรน ห้ามย้าย historical absolute paths จาก args.yaml มาใช้เป็น config
src.validation.validate_best กำหนด standalone validation ร่วมกัน เลือกจาก mAP50-95 และวิเคราะห์ Recall รายคลาส รอครบสี่ชุดก่อนเปิด test
STEEL_MODEL=baseline เปิดเว็บบน baseline checkpoint ระหว่างพัฒนา เก็บ models/best.pt สำหรับผลที่เลือกจาก tuning

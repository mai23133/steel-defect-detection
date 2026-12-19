ทำงานจาก root ด้วย Python 3.12 ใน .venv อ่าน README.md สำหรับลำดับคำสั่ง
src.validate_dataset อ่าน Roboflow export และเขียน local YAML กับรายงาน ห้ามแก้ต้นฉบับ
train ใช้ pretrained weights และ config จาก YAML ส่วน tune เลือกจาก validation แล้วส่งต่อให้ evaluate และ export
app ใช้ src.predict และไฟล์ใน models เท่านั้น ห้ามใช้บริการ training หรือ inference ของ Roboflow
รัน pytest บน CPU ห้ามเริ่ม full training, push หรือ deploy โดยไม่มีคำสั่งจากผู้ใช้ ห้ามสร้าง weights หรือ metrics สมมุติ
src.prepare_dataset รวมภาพตาม source token และภาพซ้ำก่อนแบ่ง split แล้วตรวจไฟล์จริงกับ manifest ใช้ training_data() ร่วมกันใน train/tune/evaluate รุ่นข้อมูลที่ใช้เทรนคือชื่อไดเรกทอรี prepared ไม่ใช่ hash ของ Roboflow export ตรวจ reports/prepared_dataset_summary.json และ reports/data_leakage_report.json ทุกครั้งที่ข้อมูลเปลี่ยน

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

ตรวจ checksum กับ checkpoint_sha256 ใน reports/baseline_metrics.json เปิด URL ที่ terminal แสดง เลือก CPU แล้วลองภาพหนึ่งภาพ ตรวจว่า class, confidence และพิกัดใน JSON สอดคล้องกับกรอบบนภาพ ตรวจชื่อ Baseline และพาธ experiments/baseline/weights/best.pt ใน sidebar เพื่อยืนยันว่าใช้โมเดลที่รับมา ระบบอ่านไฟล์ภายในเครื่อง การทดสอบกล้องต้องให้สิทธิ์เบราว์เซอร์ ผล NO DEFECT DETECTED หมายถึงไม่มี detection ที่ผ่าน threshold

เมื่อทีม tuning ส่งโมเดลที่เลือกแล้ว วาง models/best.pt และ models/selection.json คู่กัน แล้วเปิดด้วย `python -m streamlit run app.py` และเลือก Selected checkpoint ใน sidebar โหมด STEEL_PREVIEW=1 เดิมใช้ smoke checkpoint สำหรับทดสอบเท่านั้น การส่งมอบภายในทีมไม่ใช่การอนุญาตให้เผยแพร่ weights สาธารณะ ดู [ข้อกำหนด deployment](DEPLOYMENT.md)

## Dashboard สำหรับนำเสนอจาก checkout ปัจจุบัน

จาก root บน Arch Linux / Fish ใช้ Python 3.12 ใน .venv ตามขั้นตอนด้านบน ติดตั้ง dependencies รุ่นปัจจุบันด้วย `uv pip install -r requirements-dev.txt` และเปิดด้วย `python -m streamlit run app.py --server.address 127.0.0.1` หากใช้ NVIDIA ให้ติดตั้ง torch และ torchvision รุ่น CUDA ที่รองรับ driver ก่อน การเปิดเว็บใช้ผลการทดลองเดิมในเครื่อง

1. เปิด Inspection เลือก **Multiple Classes** ใช้ Run 02, CPU, 640 px, detection 0.25 และ review 0.65 แล้วกด **Run Inspection** ดูภาพก่อนและหลัง ตาราง และรายการที่ต้องตรวจทาน ตำหนิความมั่นใจสูงและต่ำอาจอยู่ในภาพเดียวกัน
2. เลือก **welding_line** ใน Defect zoom สลับกรอบบน crop และดาวน์โหลดภาพ จากนั้นเลือกดาวน์โหลด PNG, ZIP, JSON หรือ CSV ของ inspection การเปลี่ยนภาพหรือ settings จะมีผลเมื่อกด Run Inspection อีกครั้ง
3. เปิด Model Comparison เลือกทั้งสี่ Run และ Shared image size แล้วกด **Compare Models** เปรียบเทียบจำนวน ค่า confidence สูงสุดรายคลาส และ latency บนภาพเดียวกัน โหมด Training image size อ่านขนาดจาก args.yaml ของแต่ละ Run เวลา inference วัดหลัง warm-up แยกจาก model access
4. เปิด Model Performance อ่านตารางที่จัดอันดับด้วย training-validation mAP50-95 เลือก training curve แล้วคลิกชื่อ Run ใน legend เพื่อซ่อนหรือแสดงเส้น เปิดกราฟ standalone validation และ Final Test แยกกัน ช่อง N/A หมายถึงไม่มีค่าที่รายงานสำหรับการวัดนั้น ค่าใน SVG ใช้ความละเอียดตาม legend
5. เปิด Inspection History เลือกผลย้อนหลังแล้วดาวน์โหลด CSV หรือ JSON การรีเฟรชที่เริ่ม session ใหม่หรือล้าง history จะสิ้นสุดการเก็บประวัติชุดนั้น

ค่าเริ่มต้นคือ Run 02 เมื่อมีไฟล์ หากขาดจะเลือก checkpoint ที่มีพร้อมแจ้งสถานะ โหมด baseline และ smoke preview ยังเลือกได้ผ่าน environment variables เดิม ส่วน models/best.pt เลือกผ่าน **Selected checkpoint** ได้โดยตรง หน้า Model Performance เปิดดูได้แม้ไม่มี weights

Gallery อ่าน annotations ใน train split ของ prepared version ที่รายงานระบุ และใช้ dataset/train เมื่อไม่มี prepared copy ชุดภาพและ annotation ดูที่ [Steel Surface Defect Dataset v1 · CC BY 4.0](https://universe.roboflow.com/ai-project-o9y8q/steel-surface-defect-ejtjk/dataset/1)

ภาพหน้าจอจากการทดสอบจริงด้วย Firefox ได้แก่ [หน้า Dashboard](screenshots/steel-dashboard.png), [ผลตรวจและรายการที่ต้องตรวจทาน](screenshots/steel-inspection.png) และ [ผลเทียบสี่โมเดล](screenshots/steel-comparison.png)

# Steel Surface Inspection System

โครงงานทีมวิทยาการคอมพิวเตอร์สำหรับตรวจพื้นผิวแผ่นเหล็ก ผู้ตรวจต้องการทราบทั้งประเภทและตำแหน่งตำหนิ ระบบใช้ YOLO26 ทำ transfer learning จากภาพ Roboflow และแสดงกรอบบนภาพผ่าน Streamlit ขอบเขตการตรวจจำกัดตาม class mapping ใน export ดูโจทย์งานทีมใน [Project specification](docs/PROJECT_SPEC.md)

## เตรียมเครื่อง

เปิด Fish terminal ที่ root ของโครงการ เลือก .venv/bin/python เป็น interpreter ใน VS Code เครื่องนี้มี .venv แล้ว สำหรับเครื่องใหม่ใช้คำสั่งต่อไปนี้ (ต้องมี uv และ Python 3.12)

```fish
uv venv --python 3.12 .venv
source .venv/bin/activate.fish
nvidia-smi
```

หากใช้ CPU ติดตั้ง wheel แบบ CPU ก่อนชุด dependencies

```fish
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements-dev.txt
python -m src.check_environment
```

สำหรับ NVIDIA ให้ตรวจ driver บน host แล้วเลือกคำสั่งสำหรับ Linux และ CUDA ที่รองรับจาก [PyTorch installer](https://pytorch.org/get-started/locally/) แทนคำสั่งติดตั้ง CPU ใช้ uv pip install --reinstall กับ torch และ torchvision หากเปลี่ยนจาก CPU wheel ตรวจชื่อ GPU และ VRAM ด้วย check_environment หลังติดตั้ง

## ตรวจและเตรียมข้อมูล

ดาวน์โหลด YOLO export จาก [Roboflow dataset v1](https://universe.roboflow.com/ai-project-o9y8q/steel-surface-defect-ejtjk/dataset/1) สำหรับเครื่องนี้มีไฟล์แล้ว ใช้คำสั่งตามลำดับ

```fish
python -m src.validate_dataset
python -m src.explore_dataset
python -m pytest -q
```

คำสั่งแรกให้ exit code 1 สำหรับ export รุ่นนี้เพราะเจอ polygon หนึ่งแถว เปิด reports/dataset_summary.json ตรวจตำแหน่ง แล้วรันคำสั่งที่สองเพื่อสร้างกราฟและชุดข้อมูลแยกตามกลุ่มแหล่งที่มาด้วย seed 42 พร้อมแปลง polygon เป็นกรอบ ดู [ข้อมูลและวิธีนับ](docs/DATASET.md) และ notebooks/01 ถึง 05 สำหรับฝึกทีละขั้นตอน

## เทรนและเลือกโมเดล

เริ่มเมื่อพร้อมใช้ทรัพยากร คำสั่งต่อไปนี้ใช้ device 0 ตาม baseline บน CPU ให้เพิ่ม --device cpu ทั้งใน train และ tune ใช้ชื่อ smoke_test แยกจากการทดลองจริง การโหลด pretrained ครั้งแรกต้องมีอินเทอร์เน็ตหรือวาง yolo26n.pt และ yolo26s.pt ที่ root

```fish
python -m src.train --config configs/baseline.yaml --epochs 1 --name smoke_test
python -m src.train --config configs/baseline.yaml
python -m src.tune --config configs/experiments.yaml
```

ปรับ --model, --epochs, --imgsz, --batch, --device และ --name ได้ เลือกบางการทดลองด้วย --run longer เป็นต้น คำสั่ง tune ใช้ผล baseline ที่ตรงกัน เลือกจาก validation แล้วคัดลอก checkpoint ไป models/best.pt พร้อมเหตุผลใน selection.json ดู [วิธีเปรียบเทียบ](docs/EXPERIMENTS.md)

## ประเมิน ส่งออก และเปิดเว็บ

```fish
python -m src.evaluate --weights models/best.pt --split test
python -m src.export_model --weights models/best.pt --format onnx
python -m streamlit run app.py
```

Precision บอกสัดส่วนการตรวจพบที่ถูกต้อง Recall บอกสัดส่วนตำหนิจริงที่ตรวจพบ ส่วน mAP50-95 เฉลี่ย AP หลายระดับ IoU ตรวจรายคลาส เวลา inference และขนาดไฟล์ได้ใน reports/evaluation.json ดู confusion matrix ในโฟลเดอร์ที่รายงานระบุ หากไม่มี test ให้รายงานข้อจำกัดนั้น เลือก --split val เมื่อต้องการวิเคราะห์ validation

แอปรับไฟล์หรือกล้อง ปรับ confidence แล้วดาวน์โหลดภาพและ JSON ได้ ผล NO DEFECT DETECTED หมายถึงไม่มี detection ที่ผ่าน threshold ในภาพนั้น การประเมินผ่านมาตรฐานต้องใช้เกณฑ์ตรวจรับต่างหาก ดู [การส่งมอบและ license](docs/DEPLOYMENT.md)

## แก้ปัญหา

- CUDA unavailable ให้ตรวจ nvidia-smi จาก terminal บน host และตรวจว่า torch.version.cuda มีค่า หาก driver ใช้งานได้แต่ยังเห็น CPU wheel ให้ติดตั้ง wheel ที่ตรงกับ driver
- CUDA OOM ให้ลอง --batch 1 และตั้ง --name ใหม่ บันทึกเป็นการทดลองแยกเพื่อรักษาความหมายของการเปรียบเทียบ
- Run directory มีอยู่แล้ว ให้ตรวจผลเดิมก่อน ใช้ tune สำหรับ reuse หรือเลือกชื่อใหม่สำหรับการเริ่มใหม่
- ไม่มี best.pt ให้รัน tune หลัง baseline หรือเปิดหน้าเว็บเพื่อดูสถานะรอโมเดล
- ภาพทั้งหมดมาจาก export เดียว ข้อมูลสภาพแสง วัสดุ และแหล่งผลิตใหม่อาจทำให้ประสิทธิภาพเปลี่ยน ควรตรวจแยกตามกลุ่มการผลิตก่อนนำผลไปใช้งานจริง

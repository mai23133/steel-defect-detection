# Steel Surface Inspection System

โครงงานทีมวิทยาการคอมพิวเตอร์สำหรับตรวจพื้นผิวแผ่นเหล็ก ผู้ตรวจต้องการทราบทั้งประเภทและตำแหน่งตำหนิ ระบบใช้ YOLO26 ทำ transfer learning จากภาพ Roboflow และแสดงกรอบบนภาพผ่าน Streamlit ขอบเขตการตรวจจำกัดตาม class mapping ใน export ดูโจทย์งานทีมใน [Project specification](docs/PROJECT_SPEC.md)

## เปิด Dashboard บน Windows ด้วย PowerShell

เตรียม Git และ Python 3.12 แบบ 64-bit พร้อม Python Launcher (`py`) แล้วเปิด PowerShell หากยังไม่มีโครงการในเครื่อง ให้ดาวน์โหลด branch ที่มี Dashboard และเข้าโฟลเดอร์โครงการ

```powershell
git clone --branch feature/inspection-dashboard https://github.com/mai23133/steel-defect-detection.git
cd steel-defect-detection
py -3.12 --version
```

หากมีโครงการอยู่แล้ว ให้เปิด PowerShell ในโฟลเดอร์ที่มี `app.py` ของ branch นี้ สร้าง virtual environment บน Windows แล้วติดตั้ง dependencies ครั้งแรก คำสั่งด้านล่างเรียก Python ใน environment โดยตรง จึงใช้ได้แม้ PowerShell จำกัดการรัน activation script

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**สำหรับ NVIDIA GPU** ในขั้นตอนติดตั้ง torch และ torchvision ให้เลือก Windows, Pip และ CUDA ที่ตรงกับ driver จาก [PyTorch installer](https://pytorch.org/get-started/locally/) แล้วใช้ `.\.venv\Scripts\python.exe -m pip` เรียกคำสั่งติดตั้งแทน `pip` ตรวจด้วยคำสั่งด้านล่าง เมื่อได้ `True` จะเลือก CUDA ใน sidebar ได้

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

**เปิดเว็บครั้งแรกและครั้งถัดไป** รันจากโฟลเดอร์ที่มี `app.py`

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

เปิด Local URL ที่ PowerShell แสดง โดยปกติคือ [localhost:8501](http://localhost:8501) ไปที่ **Inspection → Sample Images → Multiple Classes → Run Inspection** เว็บจะเลือก Run 02 เมื่อมี `experiments/run_02/weights/best.pt` และแสดงภาพผลตรวจกับตารางตำหนิ กด `Ctrl+C` ใน PowerShell เพื่อปิดเว็บ

## เตรียมเครื่องบน Linux ด้วย Fish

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

ใน dataset/ มี YOLO export พร้อมภาพและ labels จาก [Roboflow dataset v1](https://universe.roboflow.com/ai-project-o9y8q/steel-surface-defect-ejtjk/dataset/1) หากต้องการตรวจข้อมูลแยก ใช้คำสั่งตามลำดับ

```fish
python -m src.validate_dataset
python -m src.explore_dataset
python -m pytest -q
```

คำสั่งแรกให้ exit code 1 สำหรับ export รุ่นนี้เพราะเจอ polygon หนึ่งแถว เปิด reports/dataset_summary.json ตรวจตำแหน่ง แล้วรันคำสั่งที่สองเพื่อสร้างกราฟและชุดข้อมูลแยกตามกลุ่มแหล่งที่มาด้วย seed 42 พร้อมแปลง polygon เป็นกรอบ ดู [ข้อมูลและวิธีนับ](docs/DATASET.md) และ notebooks/01 ถึง 05 สำหรับฝึกทีละขั้นตอน

## เริ่ม Hyperparameter Tuning หลัง clone

Baseline YOLO26n เทรนครบ 50 epochs แล้ว ประเมิน best.pt บน prepared validation 143 ภาพ 240 instances ได้ mAP50-95 **0.616956** และ Recall **0.941** ผลรายคลาสและแหล่งข้อมูลอยู่ใน [รายงาน Baseline](reports/baseline_report.md)

- **ทีม tuning** หลัง clone ให้ติดตั้ง dependencies บนเครื่อง NVIDIA ตาม [คู่มือ Run 2–4](docs/HANDOFF_TUNING.md) ตรวจการนำเข้า baseline ด้วยคำสั่งด้านล่าง โปรแกรมจะแสดงสถานะ pending ของ run ที่ยังขาด
- **ทีมเว็บ** รับ handoff/webapp.tar.gz แล้วเปิด Streamlit ด้วย baseline checkpoint ตาม [คู่มือ Web App](docs/HANDOFF_WEBAPP.md) พัฒนาได้บน CPU ระหว่างที่อีกเครื่องเทรน

```fish
python -m src.tune --config configs/experiments.yaml --check-only
```

เมื่อทีมพร้อมเริ่มทดลอง ให้รัน `python -m src.tune --config configs/experiments.yaml --run longer` แล้วทำ lower_lr และ small ตามลำดับ ใช้ validation mAP50-95 เป็น primary metric และเทียบ Recall รายคลาส บันทึกเหตุผลการเลือกเมื่อครบสี่ชุด

## ประเมิน ส่งออก และเปิดเว็บ

```fish
python -m src.evaluate --weights models/best.pt --split test
python -m src.export_model --weights models/best.pt --format onnx
python -m streamlit run app.py
```

Precision บอกสัดส่วนการตรวจพบที่ถูกต้อง Recall บอกสัดส่วนตำหนิจริงที่ตรวจพบ ส่วน mAP50-95 เฉลี่ย AP หลายระดับ IoU ตรวจรายคลาส เวลา inference และขนาดไฟล์ได้ใน reports/evaluation.json ดู confusion matrix ในโฟลเดอร์ที่รายงานระบุ หากไม่มี test ให้รายงานข้อจำกัดนั้น เลือก --split val เมื่อต้องการวิเคราะห์ validation

Dashboard รองรับภาพตัวอย่างจริง การอัปโหลดและกล้อง เลือก Run 02 เป็นค่าเริ่มต้นเมื่อมี checkpoint ใช้ Compare Models เทียบผลบนภาพเดียวกัน และ Model Performance สำหรับผล validation ดูขั้นตอนสาธิตและการส่งออกใน [คู่มือ Dashboard](docs/HANDOFF_WEBAPP.md) ผล NO DEFECT DETECTED หมายถึงไม่มี detection ที่ผ่าน threshold ในภาพนั้น การประเมินผ่านมาตรฐานต้องใช้เกณฑ์ตรวจรับต่างหาก ดู [การส่งมอบและ license](docs/DEPLOYMENT.md)

## แก้ปัญหา

- CUDA unavailable ให้ตรวจ nvidia-smi จาก terminal บน host และตรวจว่า torch.version.cuda มีค่า หาก driver ใช้งานได้แต่ยังเห็น CPU wheel ให้ติดตั้ง wheel ที่ตรงกับ driver
- CUDA OOM ให้ลอง --batch 1 และตั้ง --name ใหม่ บันทึกเป็นการทดลองแยกเพื่อรักษาความหมายของการเปรียบเทียบ
- Run directory มีอยู่แล้ว ให้ตรวจผลเดิมก่อน ใช้ tune สำหรับ reuse หรือเลือกชื่อใหม่สำหรับการเริ่มใหม่
- ไม่มี best.pt ให้รัน tune หลัง baseline หรือเปิดหน้าเว็บเพื่อดูสถานะรอโมเดล
- ภาพทั้งหมดมาจาก export เดียว ข้อมูลสภาพแสง วัสดุ และแหล่งผลิตใหม่อาจทำให้ประสิทธิภาพเปลี่ยน ควรตรวจแยกตามกลุ่มการผลิตก่อนนำผลไปใช้งานจริง

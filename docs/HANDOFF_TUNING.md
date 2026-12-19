# ส่งต่องาน Hyperparameter Tuning

เป้าหมายคือรันการทดลองที่เหลือสามชุด และส่งผลเปรียบเทียบพร้อม checkpoint ที่เลือกจาก validation mAP50-95 ใช้ [ผล baseline เดิม](../reports/baseline_report.md) เป็น Run 1

## รับไฟล์และเตรียมเครื่อง

หลัง clone ให้เปิด terminal ที่ root ของ repository ภายในมี dataset/, pretrained YOLO26n และ YOLO26s รวมทั้ง baseline checkpoint และผล validation พร้อมใช้ สำหรับเครื่อง Linux ที่มี NVIDIA GPU และ uv ให้สร้าง environment

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
nvidia-smi
```

ติดตั้ง PyTorch และ torchvision ที่รองรับ NVIDIA driver ของเครื่องผู้รับ เลือก Linux/Pip/CUDA ใน [PyTorch installer](https://pytorch.org/get-started/locally/) แล้วใช้ uv pip install ใน .venv เครื่อง baseline ใช้ Python 3.12.16, torch 2.16.0+cu132 และ Ultralytics 8.4.249 ตรวจว่า device 0 ใช้งานได้ก่อนรัน ถ้า driver รองรับ wheel แบบเดียวกับ baseline ใช้คำสั่งตัวอย่างนี้

```fish
uv pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
uv pip install -r requirements-dev.txt
python -m src.check_environment
python -m pytest -q
python -m src.tune --config configs/experiments.yaml --check-only
```

คำสั่ง --check-only จะสร้าง prepared dataset บนเครื่องผู้รับ ตรวจ fingerprint และ checksum ของ checkpoint แล้วแสดง baseline: reuse และอีกสาม run เป็น pending

## รันทีละชุด

เริ่มเมื่อ check-only ผ่าน แต่ละชุดเริ่มจาก pretrained weights ของรุ่นนั้น

| Run | ชื่อ | Model | Epoch limit | lr0 | เปลี่ยนจาก run ก่อนหน้า |
|---|---|---|---:|---:|---|
| 1 | baseline | YOLO26n | 50 | 0.01 | มีผลแล้ว |
| 2 | longer | YOLO26n | 100 | 0.01 | จำนวน epochs |
| 3 | lower_lr | YOLO26n | 100 | 0.001 | learning rate |
| 4 | small | YOLO26s | 100 | 0.001 | ขนาดโมเดล |

```fish
python -m src.tune --config configs/experiments.yaml --run longer
python -m src.tune --config configs/experiments.yaml --run lower_lr
python -m src.tune --config configs/experiments.yaml --run small
```

หรือใช้ `python -m src.tune --config configs/experiments.yaml` เพื่อทำชุดที่ยังขาดตามลำดับ Run ใช้ SGD, batch 2, seed 42, patience 20 และ augmentation จาก baseline.yaml เหมือนกัน หากโฟลเดอร์ run ค้างจากความผิดพลาด ให้เก็บสำเนา log และย้าย run ที่ค้างออกก่อนลองใหม่ หากเกิด OOM ให้รายงานทีมก่อนเปลี่ยน batch ของการทดลองเปรียบเทียบ

## อ่านผลและส่งมอบ

แต่ละ run วัด best.pt ด้วย src.validation.validate_best บน prepared val เดียวกันที่ imgsz 640, batch 2, device 0, rect=True, conf=0.001, iou=0.7 และ augment=False เก็บตัวเลขเต็มพร้อม settings, per-class Recall และ checksum ใน completed.json ใช้ reports/comparison.csv เทียบ validation mAP50-95 และ Recall ของทั้งสามคลาส โดยดู welding_line เป็นพิเศษเมื่อเทียบกับ baseline 0.897 ตัวเลข threshold ใน dashboard ใช้สำหรับ inference เท่านั้น

ระบบเลือกค่าสูงสุดและเก็บเหตุผลใน models/selection.json หากคะแนนเท่ากันใช้ลำดับใน YAML ผลเลือกที่มี candidates น้อยกว่าสี่ชื่อยังเป็นผลระหว่างทาง ส่ง reports/comparison.csv, reports/figures/comparison.png, completed.json ของทุก run และ models/best.pt พร้อม selection.json ให้ทีม หลังตกลงผู้ชนะครบสี่ชุดแล้วจึงประเมิน test ครั้งสุดท้ายด้วย `python -m src.evaluate --weights models/best.pt --split test` การส่งต่องานครั้งนี้ยังไม่ได้รันขั้นตอนนั้น

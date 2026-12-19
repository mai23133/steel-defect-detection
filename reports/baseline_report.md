# ผล Baseline บน Prepared Validation Set

YOLO26n ทำ transfer learning ครบ 50 epochs ด้วย SGD, lr0 0.01, batch 2, imgsz 640, seed 42, workers 2 และ patience 20 บน RTX 3050 Laptop GPU เวลาเทรน 0.296 ชั่วโมง (ประมาณ 17.8 นาที) ไฟล์ best.pt มีขนาด 5,434,309 bytes หรือ 5.43 MB มีทั้ง best.pt และ last.pt ใน run ต้นทาง

## ผลสำหรับเปรียบเทียบ Run 2–4

ประเมิน best.pt แบบ standalone ด้วย Ultralytics 8.4.249 บน validation 143 ภาพ รวม 240 instances ตัวเลขตารางปัดเป็นสามตำแหน่ง ส่วนการเลือกโมเดลใช้ validation mAP50-95 เต็มความละเอียด

| คลาส | Instances | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|---:|
| รวม (ค่าเฉลี่ยข้ามคลาส) | 240 | 0.915 | 0.941 | 0.949 | **0.617** |
| crescent_gap | 63 | 0.991 | 0.984 | 0.999 | 0.875 |
| punching_hole | 70 | 0.898 | 0.943 | 0.976 | 0.555 |
| welding_line | 107 | 0.856 | 0.897 | 0.874 | 0.421 |

welding_line มี Recall ต่ำสุด แม้มีตัวอย่าง validation มากสุด เมื่อเพิ่ม epochs หรือลด learning rate ให้ดูว่ารอยเชื่อมที่เคยพลาดตรวจพบมากขึ้นหรือไม่ พร้อมตรวจ Precision เพื่อดูการแจ้งเตือนผิด ส่วน punching_hole มี AP50 สูงถึง 0.976 แต่ AP50-95 เหลือ 0.555 ควรตรวจความพอดีของกรอบบนภาพ validation เมื่อเปรียบเทียบผล

## ที่มาของตัวเลข

- experiments/baseline/args.yaml บันทึก config จริง และชี้ไปยัง prepared fingerprint ที่ตรงกับ completed.json ชุดข้อมูลแบ่งเป็น train 495, val 143 และ test 71 ภาพ
- results.csv มี 50 แถว ตั้งแต่ epoch 1 ถึง 50 ค่า validation mAP50-95 ระหว่างเทรนสูงสุด 0.61303 ที่ epoch 44 แถวสุดท้ายมีค่า 0.60681
- training.log บันทึกเวลาเทรนและการตรวจ best.pt ภายใน trainer รอบนั้นได้ P 0.912, R 0.941, mAP50 0.947 และ mAP50-95 0.613
- completed.json บันทึก mAP50-95 **0.616956046993898** จาก standalone validation หลังเทรน การตรวจส่งมอบโหลด best.pt เดิมวัดซ้ำบน GPU ด้วย split และ settings เดิม ได้ค่าเต็มตรงกัน จึงใช้ผล standalone ทั้งชุดสำหรับตารางและเป็นตัวเทียบทุก run
- Fingerprint ของข้อมูลคือ `d4911edbd6135f7555a0ce10a0e5a4c24c171990b79a5d26a461778e97f4354d` ดู config ของการวัด, SHA-256 ของ checkpoint และผลรายคลาสเต็มความละเอียดใน [baseline_metrics.json](baseline_metrics.json)

รายงานนี้ใช้ validation เท่านั้น ผลในตารางยังไม่ใช่ค่าประเมินสุดท้ายบนชิ้นงานจาก test set

# การทดลองแบบควบคุม

| ชื่อ run | Model | Epoch limit | lr0 |
|---|---|---:|---:|
| baseline | YOLO26n | 50 | 0.01 |
| longer | YOLO26n | 100 | 0.01 |
| lower_lr | YOLO26n | 100 | 0.001 |
| small | YOLO26s | 100 | 0.001 |

เทียบแต่ละแถวกับแถวก่อนหน้า ใช้ SGD, batch 2, imgsz 640, seed 42 และ patience 20 เหมือนกัน Early stopping อาจทำให้จำนวน epoch จริงต่ำกว่าเพดาน ใช้ Ultralytics รุ่นเดียวกันทั้งสี่ชุด ตรวจ augmentation และค่าจริงจาก args.yaml ในแต่ละ run

ดู results.csv สำหรับผลราย epoch และ weights สำหรับ best.pt และ last.pt ส่วน completed.json เขียนหลังโหลด best.pt มาวัด validation ซ้ำเท่านั้น tune อ่านผลเดิมเมื่อ config และ fingerprint ตรงกัน เลือก validation mAP50-95 สูงสุด กรณีเสมอเลือก run แรกตาม YAML รายงาน comparison.csv และกราฟรวมเฉพาะ run ที่เสร็จแล้ว หากเลือกเพียงบาง run โมเดลจะเป็นผู้ชนะชั่วคราว ควรรอครบสี่ชุดก่อนเปิด test

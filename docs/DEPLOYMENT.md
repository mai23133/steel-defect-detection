# เปิดระบบตรวจภาพ

**ภายในเครื่อง** วาง models/best.pt และ models/selection.json จาก tune แล้วเปิด python -m streamlit run app.py จาก root เลือก CPU หรือ GPU ที่ PyTorch ตรวจพบ กล้องต้องได้รับอนุญาตจากเบราว์เซอร์

**Streamlit Community Cloud** เตรียม repository ที่อนุญาตให้เผยแพร่แล้ว เลือก app.py เป็น entrypoint และ Python 3.12 ใน advanced settings ใช้ CPU ตรวจ RAM และขนาดโมเดลของแผนบริการก่อนเปิดให้ใช้งาน ใช้ requirements.txt สำหรับ runtime และเก็บ requirements-dev.txt สำหรับเครื่องพัฒนา หากระบบ Linux ขาด libGL ให้ระบุ libgl1 ใน packages.txt ของ deployment ตามสภาพแวดล้อมจริง

**ส่งมอบ weights** เก็บ checkpoint ที่ผ่านการเลือกพร้อม selection.json ใน artifact storage ที่ควบคุมสิทธิ์ ระบุ version และเทียบ SHA-256 ก่อนใช้งาน สำหรับ Community Cloud ให้เตรียม deployment repository ที่มีไฟล์จริงทั้งคู่ใน models/ ตามสิทธิ์เผยแพร่ โครงการพัฒนา ignore weights จึงต้องเพิ่มไฟล์ที่อนุมัติอย่างเจาะจง แอปอ่านไฟล์ local ทุกครั้งที่โหลดโมเดล

**สิทธิ์เผยแพร่** Roboflow export ระบุ CC BY 4.0 ให้ระบุผู้จัดทำตามข้อมูลที่มี ลิงก์แหล่งข้อมูล ลิงก์ license และการแปลง annotation Ultralytics เสนอ AGPL-3.0 และ Enterprise ตรวจเงื่อนไขของโค้ด pretrained weights โมเดลที่ฝึกต่อ และรูปแบบบริการของทีมก่อนเผยแพร่ โครงการนี้ยังไม่มีการเลือก license สำหรับโค้ดของทีม [Dataset license](https://creativecommons.org/licenses/by/4.0/) · [Ultralytics licensing](https://www.ultralytics.com/license)

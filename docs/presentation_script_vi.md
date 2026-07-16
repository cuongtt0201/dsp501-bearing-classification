# Kịch bản thuyết trình (10-12 phút, 14 slides)

Thời lượng gợi ý cho từng slide ghi trong ngoặc. Tổng ≈ 11 phút, chừa 1 phút dự phòng.
Slide tiếng Anh, nói tiếng Việt (hoặc Anh tùy yêu cầu lớp).

---

**Slide 1 — Title (20s)**
Chào thầy/cô và các bạn. Nhóm 4 xin trình bày đề tài: phân loại 3 giai đoạn sức khỏe
vòng bi trong thí nghiệm chạy-đến-hỏng, dùng FIR filter, STFT và xu hướng nhiệt độ.

**Slide 2 — Motivation & Problem (60s)**
Vòng bi là bộ phận hay hỏng nhất trong máy quay công nghiệp. Mục tiêu của bảo trì dự
đoán là phát hiện được giai đoạn ĐANG xuống cấp, chứ không phải đợi hỏng hẳn.
Nghiên cứu hiện có 2 lỗ hổng: (1) đa số chia dữ liệu train/test ngẫu nhiên theo cửa
sổ — các cửa sổ cạnh nhau gần giống hệt nhau nên bị "lộ đề", điểm ảo; (2) hầu hết chỉ
dùng rung động, bỏ qua nhiệt độ. → Bài toán của nhóm: phân loại 3 giai đoạn một cách
bền vững, dưới cách đánh giá CHỐNG lộ đề, dùng cả rung động + nhiệt độ.

**Slide 3 — RQs (45s)**
Nhóm đặt 4 câu hỏi nghiên cứu đo đếm được: RQ1 lọc FIR có giúp không; RQ2 thêm nhiệt
độ có giúp không; RQ3 deep learning có hơn SVM cổ điển không; RQ4 model học giai đoạn
sớm có đoán được giai đoạn muộn chưa từng thấy không. Nguyên tắc thiết kế: mọi thí
nghiệm là so sánh ĐỐI CHỨNG — 4 model chỉ khác nhau đúng 1 thành phần.

**Slide 4 — Dataset (45s)**
Dữ liệu công khai của Jung et al. 2024: 129 file CSV = toàn bộ vòng đời một vòng bi,
mỗi file 78 giây, tần số 25.6 kHz, 4 kênh đồng bộ. Nhãn gán theo phần trăm vòng đời:
0-60% Healthy (77 file), 60-90% Degrading (39), 90-100% Fault (13) — mất cân bằng lớp
như thực tế. Cắt cửa sổ 1 giây chồng lấp 50% → gần 20.000 mẫu.

**Slide 5 — Pipeline (60s)**
Đây là kiến trúc late-fusion: nhánh trên xử lý rung động — lọc FIR, biến thành ảnh
spectrogram, cho qua CNN kiểu ResNet ra vector 256 chiều. Nhánh dưới xử lý nhiệt độ —
6 con số thống kê, qua lớp Linear ra 32 chiều. Ghép lại 288 chiều → phân loại 3 lớp.
Model rất nhẹ: 1.2 triệu tham số, train được trên GPU laptop 4GB. Điểm quan trọng:
tắt nhánh nhiệt độ đi là có ngay baseline chỉ-rung-động — đảm bảo so sánh công bằng.

**Slide 6 — FIR (45s)**
Kỹ thuật DSP thứ nhất: FIR high-pass 101 tap thiết kế bằng cửa sổ Hamming, cắt ở 50Hz,
pha tuyến tính, suy hao dải chặn ~47dB. Ý định: loại tần số quay trục ~29.5Hz — thành
phần không mang thông tin hỏng hóc — giữ lại dải kHz nơi có dấu hiệu lỗi vòng bi.
(Lát nữa sẽ thấy kết quả ablation thú vị về filter này.)

**Slide 7 — STFT (45s)**
Kỹ thuật thứ hai: STFT biến mỗi giây tín hiệu thành "bức ảnh" thời gian-tần số
160×160, có chuẩn hóa theo từng hàng tần số. Lưu ý: 3 giai đoạn nhìn BẰNG MẮT gần như
giống nhau — khác biệt nằm ở kết cấu texture tinh vi. Đó chính là lý do cần CNN, và
cũng là lý do cần thêm nhiệt độ.

**Slide 8 — Temperature (45s) — HÌNH ĐINH CỦA BÀI**
Kỹ thuật thứ ba, và đây là hình quan trọng nhất: nhiệt độ vòng bi đi ngang ~42°C suốt
giai đoạn khỏe, bắt đầu nhích lên khi xuống cấp, và VỌT lên hơn 100°C khi sắp hỏng —
trong khi nhiệt độ môi trường phẳng lặng. Chỉ cần 6 con số (mean/std/slope × 2 kênh)
là bắt được xu hướng này, gần như miễn phí về tính toán.

**Slide 9 — Protocol (60s)**
Đánh giá chống lộ đề: train 2 pha. Pha A học trên split stratified để có giám sát đủ
3 lớp. Pha B fine-tune theo trục thời gian: học 0-60% vòng đời, thi trên 70-100% —
đúng kịch bản triển khai thật. Không thể train pha B từ đầu vì đoạn 0-60% chỉ toàn
nhãn Healthy. Bên phải là phát hiện phương pháp luận của nhóm: gộp ~155 cửa sổ tương
quan mỗi file làm điểm file-level bão hòa 100% ở MỌI model — che mất khác biệt thật —
nên nhóm báo cáo thêm điểm window-level làm tín hiệu chính.

**Slide 10 — Results (90s) — SLIDE QUAN TRỌNG NHẤT**
Kết quả trên bài thi khó nhất — dữ liệu cuối đời chưa từng thấy: SVM cổ điển đạt 80%,
CNN chỉ-rung-động 97.2%, model đề xuất 98.3%. Trả lời được 3 câu hỏi: RQ3 — deep
learning vượt SVM tới 20 điểm Macro-F1, SVM đặc biệt yếu ở lớp Fault; RQ2 — thêm nhiệt
độ tăng thêm hơn 1 điểm, tập trung đúng ở lớp Fault (F1 từ 0.960 lên 0.975), đúng chỗ
vật lý dự đoán; RQ4 — học giai đoạn sớm vẫn đoán đúng 98% giai đoạn muộn.

**Slide 11 — FIR ablation (60s)**
Còn RQ1? Kết quả bất ngờ: bản KHÔNG lọc FIR ngang bằng, thậm chí nhỉnh hơn chút —
chênh lệch dưới 0.01, trong phạm vi nhiễu. Giả thuyết H1 bị bác bỏ. Giải thích bằng
DSP: bước chuẩn hóa per-frequency đã z-score từng hàng tần số của spectrogram — thành
phần trục quay gần như hằng số trong một cửa sổ nên đã bị "san phẳng" sẵn — filter bị
làm thay việc. Bài học: chuẩn hóa trong pipeline có thể thay thế tiền xử lý cổ điển,
và chỉ ablation mới phát hiện được điều đó. Đây là kết quả âm tính nhưng có giá trị
khoa học.

**Slide 12 — Error analysis (45s)**
Phân tích lỗi: chỉ 199 trên ~20.000 cửa sổ bị sai (1%), nhưng 65% khối lượng lỗi nằm
trong ±5% quanh 2 ranh giới giai đoạn — gấp 8 lần nơi khác. Điều này hợp lý: nhãn cắt
theo ngưỡng cứng nhưng máy xuống cấp từ từ, nên cửa sổ sát ranh giới vốn dĩ mơ hồ.
Xa ranh giới thì gần như tuyệt đối — đủ tốt cho báo động bảo trì thực tế.

**Slide 13 — Conclusion (45s)**
Kết luận: pipeline đa phương thức đạt 98.25% accuracy trên dữ liệu cuối đời chưa từng
thấy, chạy trên GPU laptop 4GB. Nhiệt độ và deep learning được xác nhận đóng góp; FIR
thì không (bị chuẩn hóa thay thế). Và cách đánh giá quan trọng ngang với model.
Hướng phát triển: nhiều vòng bi hơn, ranh giới giai đoạn học được, model tuần tự.
Toàn bộ tái lập được bằng một lệnh duy nhất.

**Slide 14 — Q&A (10s)**
Cảm ơn thầy/cô và các bạn. Nhóm sẵn sàng nhận câu hỏi.

---

## Câu hỏi dự kiến & cách trả lời

1. **"Nhìn spectrogram 3 giai đoạn giống nhau mà?"** → Chính xác — mắt người không
   phân biệt được, đó là lý do cần CNN học texture; và vì rung động khó phân biệt nên
   nhiệt độ mới có giá trị bổ khuyết (chỉ vào slide 8).
2. **"Sao FIR không giúp mà vẫn để trong pipeline đề xuất?"** → Đề xuất ban đầu dựa
   trên giả thuyết hợp lý; ablation cho thấy nó dư thừa do normalization. Báo cáo
   trung thực kết quả âm tính là một phần của quy trình khoa học — và giữ nó trong so
   sánh chính là đóng góp của ablation study.
3. **"File-level accuracy 100% có đáng tin không?"** → Không phải tin hay không —
   nhóm chỉ ra nó là ceiling effect do gộp cửa sổ tương quan, nên chuyển sang
   window-level làm metric chính. Đây là phát hiện phương pháp luận của nhóm.
4. **"Chỉ 1 vòng bi thì tổng quát hóa được không?"** → Đúng là giới hạn (đã ghi trong
   Threats to Validity), giống cả paper tham khảo và dataset gốc. Future work số 1
   là multi-run validation.
5. **"Nhãn 60/90% lấy đâu ra?"** → Theo reference paper, là ngưỡng thực nghiệm trên
   trục vòng đời chuẩn hóa; nhãn proxy — lỗi tập trung ở ranh giới phản ánh đúng
   tính mơ hồ đó.

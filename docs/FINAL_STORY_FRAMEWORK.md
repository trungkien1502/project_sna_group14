# Khung báo cáo và slide cuối kỳ – Nhóm 14, đề tài A.25

Dựa trên Special Lecture 02 (Data storytelling và Report writing) và template báo cáo của thầy. Số liệu lấy từ các file kết quả trên Drive (`experiments/`) và doc báo cáo cuối kỳ (bản nháp).

Quy ước đánh số: thí nghiệm "vector user gộp từ sách" gọi là **E5** trong doc và slide (trước đây gọi là E6). Thư mục kết quả trên Drive (`experiments/E6_user_profile/`) và notebook (`proposal/18_E6_UserProfile_ItemMean.ipynb`) giữ tên cũ để khớp code; phụ lục A.1 của doc ghi rõ điều này. Notebook 17 (PopAlign, SemGraph) không chạy, chỉ nhắc ở Future Work và không đánh số.

Cách dùng file này:
- Phần 1: chốt câu chuyện trước khi viết bất cứ thứ gì.
- Phần 2: khung doc báo cáo, từng mục cần viết gì.
- Phần 3: khung slide, từng slide nói gì.
- Phần 4–5: checklist trước khi nộp và câu hỏi dự phòng.


## 1. Câu chuyện

### 1.1 Câu chốt (nói ở đầu bài, nhắc lại ở cuối bài, là câu cuối của Abstract)

Ngữ nghĩa từ LLM giúp gợi ý tốt hơn chủ yếu nhờ mô tả sách, không nhờ profile user. Vì vậy có thể bỏ profile user do LLM viết mà không mất độ chính xác, và còn gợi ý được nhiều sách ít phổ biến hơn.

### 1.2 Mạch câu chuyện: E1–E5 (slide 6 và 11 của thầy)

Mỗi thí nghiệm trả lời một câu hỏi, và câu trả lời của thí nghiệm trước dẫn tới câu hỏi của thí nghiệm sau. Thứ tự E1–E5 khớp với RQ1–RQ4 và với proposal, nên vẫn là kể theo câu hỏi chứ không theo thứ tự đã làm.

| Thí nghiệm | Câu hỏi | Nội dung | Trả lời ngắn | Dẫn sang |
|---|---|---|---|---|
| Mở đầu | Vấn đề là gì, còn thiếu gì? | | LightGCN chỉ học từ tương tác nên sách ít người đọc hiếm được gợi ý. RLMRec thêm ngữ nghĩa LLM và tăng Recall, nhưng không nói lợi ích đến từ đâu và có giúp sách ít phổ biến không. | RQ1–RQ4 |
| E1 | Kết quả có đáng tin không? | Tái hiện + kiểm tra rò rỉ | Tái hiện khớp paper (+5,7%); profile chỉ dùng dữ liệu train. | Ngữ nghĩa thay đổi độ phổ biến ra sao? Lợi ích đến từ đâu? |
| E2 (RQ1) | Ngữ nghĩa thay đổi mức tập trung vào sách phổ biến ra sao? | Chỉ số độ phổ biến, 5 nhóm G1–G5 | Gợi ý dịch sang sách phổ biến trung bình; đuôi dài (G5) chưa được lợi. | Lợi ích đến từ đâu? |
| E3 (RQ2) | Lợi ích đến từ đâu? | Ablation, xáo embedding, E3C, E3D, phân tích lỗi | Từ mô tả sách, và mô tả phải đúng. Profile user gần như không đóng góp. Tăng trọng số không giúp đuôi dài. | E5 |
| E4 (RQ3) | Số lớp ảnh hưởng thế nào? | 1, 2, 3 lớp | 2 lớp có ngữ nghĩa đã vượt 3 lớp không có. | |
| E5 (RQ4) | Từ kết quả E3: bỏ profile user do LLM viết được không? | Vector user gộp từ sách | Được: độ chính xác giữ nguyên, đuôi dài tốt hơn ở cả 3 seed, 0 lần gọi GPT, phía user không thể rò rỉ. | Kết luận |
| Kết luận | Rút ra điều gì mới? | | Câu chốt + đóng góp + hạn chế + Future Work | |

E5 là vòng lặp thứ hai của cùng nghiên cứu (Special Lecture 01, slide 4, 7, 17: kết quả ablation và phân tích lỗi là nguồn ý tưởng cho phương pháp đề xuất), không phải một câu chuyện mới. Khi trình bày E5, mở đầu bằng một câu nối lại kết quả E3.

### 1.3 Vai trò của từng thí nghiệm

Không phải thí nghiệm nào cũng nói dài như nhau.

| Thí nghiệm | Vai trò | Nói bao lâu |
|---|---|---|
| E1 tái hiện | Mốc, để người nghe tin kết quả | 1 slide |
| Kiểm tra rò rỉ profile | Lý do để tin kết quả | 2–3 câu |
| E2 + nhóm độ phổ biến G1–G5 | Trả lời RQ1 | 1 slide, nói kỹ |
| E3 ablation + xáo embedding | Trả lời RQ2, bằng chứng mạnh nhất | 1 slide, nói kỹ |
| E3C trọng số alignment | Thuộc E3, chứng minh "tăng trọng số không giải quyết đuôi dài" | 1 câu |
| E3D mức đồng thuận | Thuộc E3, giả thuyết không được ủng hộ | 1 câu |
| Phân tích lỗi theo user | Thuộc E3 | 1 slide |
| E4 số lớp | Trả lời RQ3 | 1 câu hoặc gộp slide |
| E5 vector user gộp từ sách | Trả lời RQ4, phương pháp đề xuất | 2 slide |
| PopAlign, SemGraph (notebook 17) | Chưa chạy | Chỉ nhắc ở Future Work, không đánh số |

### 1.4 Ba phát hiện theo Observation → Insight → Implication (slide 7–8)

Phát hiện 1 thuộc E2; phát hiện 2 và 3 thuộc E3.

Phát hiện 1 – Gợi ý dịch sang sách phổ biến trung bình, chưa tới đuôi dài
- Observation: tỷ lệ gợi ý nhóm G1 giảm 87,6% → 81,3%, G2–G4 tăng (Recall G2 0,064 → 0,091). G5 chiếm 14,4% sách test nhưng chỉ được 0,5% lượt gợi ý. Tăng λ_kd lên 0,05 thì APLT 24,93% nhưng Recall sập còn 0,0740.
- Insight: giải thích nghịch lý ARP giảm nhưng Spearman tăng: gợi ý được nhiều đầu sách hơn, nhưng số lần gợi ý vẫn xếp theo độ phổ biến.
- Implication: không nói chung là "giảm Popularity Bias". Đuôi dài cần cách khác (Future Work).

Phát hiện 2 – Lợi ích đến từ ngữ nghĩa phía sách, và phải đúng đối tượng
- Observation: Item-only 0,1487 gần bằng Full 0,1489; User-only chỉ 0,1443. Xáo mô tả sách còn 0,1347, thấp hơn LightGCN (0,1409); xáo cả hai còn 0,1203 (−14,6%). Cả 3 seed cùng chiều.
- Insight: lợi ích không đến từ việc thêm một loss phụ. Ngữ nghĩa sai còn gây hại. Phía user gần như không đóng góp.
- Implication: profile user do LLM viết (tốn 11.000 lần gọi API) có thể không cần. Dẫn tới E5.

Phát hiện 3 – Ngữ nghĩa giúp khi sách test đúng gu đã mô tả
- Observation: 232 user được cải thiện, 171 user bị giảm. Số sách train gần như nhau (16,8 và 17,1), nhưng sách test của nhóm bị giảm phổ biến hơn (43,4 so với 27,1 tương tác).
- Insight: ngữ nghĩa kéo gợi ý về đúng gu đã mô tả, nên trượt khi user đọc một cuốn rất phổ biến nằm ngoài gu.
- Implication: ngữ nghĩa là hướng dẫn trong lúc train; hướng dẫn quá chặt theo gu có cái giá.


## 2. Khung doc báo cáo

Bố cục theo slide 14 và template của thầy. Giới hạn: kiểm tra số trang template cho phép (bản nháp hiện ghi ≤ 12 trang).

| Mục | Viết gì | Lấy từ | Quy tắc của thầy | Tình trạng doc |
|---|---|---|---|---|
| A. Information | Đề tài, môn, thời gian, 6 thành viên, GV | Mini Proposal | | Xong, cần sửa dòng "Group: 14 – Nhóm 14" và kiểm tra thời gian |
| Abstract | 5 câu: bối cảnh → vấn đề → cách làm → kết quả có số → đóng góp | Câu chốt 1.1 | Slide 15, 36–44: có số, có baseline, không chung chung | Xong, đọc lại đủ 5 ý chưa |
| 1.1 Motivation | Vì sao gợi ý sách thiên về sách phổ biến là vấn đề | | | Xong |
| 1.2 Problem & Gap | RLMRec chỉ báo cáo độ chính xác tổng; 3 điều chưa rõ | Paper RLMRec | | Xong |
| 1.3 RQ & Hypotheses | RQ1–RQ4, H1–H4 (RQ4/H4 kiểm chứng bằng E5) | | | Xong |
| 1.4 Objectives & Scope | Mục tiêu, phạm vi, giả định, ngoài phạm vi | | | Xong |
| 1.5 Contributions | 3–4 đóng góp dạng "chứng minh được điều gì" | Mục 1.4 file này | Slide 17–18: không viết "nhóm dùng X" | Xong |
| 2. Related Work | LightGCN, RLMRec, Popularity Bias; bảng so sánh công trình | Mini Proposal | | Xong |
| 3.1 Overview | Bảng 5 thí nghiệm E1–E5, mỗi thí nghiệm một câu hỏi; E5 là vòng thứ hai | | Slide 13: logic, không timeline | Xong |
| 3.2 Data | Amazon-book, ngữ nghĩa, cách chia head/tail và G1–G5 | | | Xong |
| 3.3 Evaluation | Chỉ số, baseline, quy tắc chọn checkpoint, 3 seed, ddof=1 | | | Xong |
| 3.4 Model Design | RLMRec-Con (loss) + phương pháp đề xuất (lý do, cách làm) | | | Xong. Nên thêm 1 hình sơ đồ RLMRec và chỗ đề xuất thay đổi |
| 3.5 Implementation | Commit, siêu tham số, môi trường | | | Xong |
| 4.1 Settings | Cùng dữ liệu, mỗi thí nghiệm đổi 1 yếu tố | | Slide 19 | Xong |
| 4.2 E1 | Bảng độ chính xác, kiểm tra rò rỉ | E1, audit | Slide 19 | Xong |
| 4.3 E2 (RQ1) | Bảng chỉ số độ phổ biến, bảng G1–G5; phát hiện 1 | E2, G1–G5 | Slide 7–8: O → I → I | Xong. Thiếu hình |
| 4.4 E3 (RQ2) | Bảng ablation và xáo embedding; E3C, E3D; phân tích lỗi, user 8785 và 10961; phát hiện 2 và 3 | E3, shuffle, E3C, E3D, error | Slide 7–8, 19: ablation, error analysis, định tính | Xong. Thiếu hình |
| 4.5 E4 (RQ3) | Một đoạn, bảng đầy đủ ở phụ lục | E4 | | Xong |
| 4.6 E5 (RQ4) | Câu nối từ E3; bảng E5, so từng seed, Spearman, cosine | E5 (thư mục E6_user_profile) | | Xong |
| 5. Discussion | H1–H4 có được ủng hộ không, bài học, hạn chế | | Slide 20: không nhắc lại số | Xong |
| 6. Conclusion & Future Work | Câu chốt; PopAlign, SemGraph, profile sách, thêm seed | | | Xong |
| References | [1]–[5] | | | Xong |
| Appendix A | A.1 ghi chú tên thư mục E5; bảng đầy đủ A.2–A.6 | | | Xong; cắt nếu vượt số trang |
| Appendix B | Timeline, phân công, tiến độ | | | B.1, B.2 nhóm tự điền |

Hình cần thêm vào doc (slide 10: mỗi hình phải trả lời "chứng minh điều gì"):

| Hình | Chứng minh | Đặt ở |
|---|---|---|
| H1. Sơ đồ RLMRec-Con và chỗ phương pháp đề xuất thay đổi | Ngữ nghĩa vào qua loss, đề xuất chỉ thay cách tạo vector user | 3.4 |
| H2. Cột Recall@20: LightGCN, User-only, Item-only, Full, xáo user, xáo sách, xáo cả hai | Phát hiện 2 (E3) | 4.4 |
| H3. Tỷ lệ được gợi ý G1–G5 (LightGCN, RLMRec-Con) so với tỷ lệ test | Phát hiện 1 (E2) | 4.3 |
| H4. Cột Recall@20 và Tail Recall: profile LLM, Item-only, vector gộp từ sách | Kết quả E5 | 4.6 |


## 3. Khung slide

Khoảng 15 slide. Thời lượng: [điền theo yêu cầu của thầy]. Tiêu đề mỗi slide là một câu kết luận, không phải tên thí nghiệm. Luôn có LightGCN làm mốc. Tối đa 4 hình trong cả bài (dùng lại H1–H4 của doc).

| # | Thí nghiệm | Tiêu đề (câu kết luận) | Nội dung trên slide | Hình | Lời nói chính |
|---|---|---|---|---|---|
| 1 | Bìa | Ngữ nghĩa từ LLM giúp gợi ý sách đến đâu? | Đề tài, nhóm, thành viên, GV | | |
| 2 | Mở đầu | Gợi ý chỉ dựa vào tương tác thì thiên về sách phổ biến | LightGCN, RLMRec +5,7%; câu hỏi còn bỏ ngỏ | | "Con số tăng không cho biết lợi ích đến từ đâu" |
| 3 | Mở đầu | Bốn câu hỏi nghiên cứu | RQ1–RQ4 | | |
| 4 | E1 | Chỉ phân tích khi kết quả tái hiện đáng tin | Khớp paper (0,1409 / 0,1489 so với 0,1411 / 0,1483); rò rỉ: train 14,24%, test 0,103%, 62 lượt so với 10.300 kỳ vọng; mỗi thí nghiệm đổi 1 yếu tố, 3 seed | | Audit chỉ 30 giây |
| 5 | E1 | RLMRec thêm ngữ nghĩa qua loss, không qua đồ thị | Làn đồ thị, làn ngữ nghĩa, loss, lúc dự đoán chỉ dùng e | H1 | Giúp người nghe hiểu các kết quả sau |
| 6 | E2 | Gợi ý dịch sang sách phổ biến trung bình, chưa tới đuôi dài | G1 87,6% → 81,3%; G5 14,4% test, 0,5% gợi ý | H3 | Phát hiện 1; giải thích nghịch lý ARP và Spearman |
| 7 | E3 | Lợi ích đến từ ngữ nghĩa phía sách, và phải đúng đối tượng | Item-only ≈ Full; xáo sách < LightGCN; E3C: λ_kd 0,05 làm Recall sập | H2 | Phát hiện 2; kết quả mạnh nhất, nói kỹ |
| 8 | E3 | Ngữ nghĩa giúp khi sách test đúng gu đã mô tả | 232 / 171 user; 27,1 so với 43,4; user 8785 và 10961 | | Phát hiện 3; ví dụ cụ thể, dễ nhớ |
| 9 | E4 | 2 lớp có ngữ nghĩa đã vượt 3 lớp không có | E4: RLMRec-Con 2 lớp (0,1455) vượt LightGCN 3 lớp (0,1409); kèm một dòng E3D: không ủng hộ giả thuyết | | Mỗi ý một câu |
| 10 | E5 | Từ kết quả E3: profile user do LLM viết có thể bỏ | Lý do: phía user đóng góp ít, tốn 11.000 lần gọi API, là chỗ có nguy cơ rò rỉ. Cách làm: vector user = trung bình vector sách train | Sơ đồ trước/sau (dùng lại H1) | Nối implication của phát hiện 2 sang E5: "vòng lặp thứ hai" |
| 11 | E5 | Vector gộp từ sách giữ độ chính xác, gợi ý đuôi dài tốt hơn | Bảng E5 rút gọn: Recall 0,1489 = 0,1489; Tail 0,0478 → 0,0510; độ phủ 66,4% → 71,8%; 0 lần gọi API | H4 | |
| 12 | E5 | Kết quả nhất quán ở cả 3 seed, nhưng chưa phải giảm Popularity Bias | NDCG, Tail Recall, APLT, độ phủ cao hơn 3/3 seed; Recall 2/3; ≈ Item-only; Spearman 0,769 → 0,787 | | Nói rõ độ tin cậy và giới hạn (slide 9) |
| 13 | Conclusion | Câu chốt | Câu chốt mục 1.1 + trả lời RQ1–RQ4 một dòng mỗi câu | | Nhắc lại đúng câu đã nói ở slide 2 |
| 14 | Contribution | Bốn đóng góp | Đối chứng xáo embedding; phân tích 5 nhóm độ phổ biến; kiểm tra rò rỉ bằng tỷ lệ nhắc tên; vector user gộp từ sách | | Dạng "chứng minh được" |
| 15 | Future Work | Hạn chế và hướng tiếp theo | 3 seed, 1 dataset, chưa kiểm tra profile sách; đuôi dài G5 vẫn 0,66%: PopAlign, SemGraph, dùng ngữ nghĩa lúc dự đoán | | |
| 16 | Kết | Cảm ơn, hỏi đáp | | | |


## 4. Checklist trước khi nộp

Báo cáo:
- Không viết theo timeline hay theo từng góp ý của thầy (slide 13).
- Abstract đủ 5 câu, có số, có baseline (slide 15).
- Contribution là điều mới chứng minh được (slide 17–18).
- Results có định lượng, định tính, ablation, error analysis (slide 19).
- Discussion không nhắc lại số (slide 20).
- Mọi số trong doc khớp CSV trên Drive; SD dùng ddof=1; dấu thập phân phẩy.
- Không có ô "[chờ kết quả]" hay số ước đoán.
- Đúng giới hạn số trang.

Slide (slide 9–10):
- Mỗi tiêu đề là một câu kết luận.
- Không slide nào chỉ có số mà không có câu giải thích.
- Tối đa 4 hình, mỗi hình trả lời được "chứng minh điều gì".
- Luôn có LightGCN làm mốc.
- Nói rõ 3 seed, SD, số seed cùng chiều.
- Mở đầu và kết thúc bằng cùng câu chốt.


## 5. Câu hỏi dự phòng

- Vector gộp từ sách gần bằng Item-only, vậy sao không bỏ hẳn phía user?
  Trên dữ liệu này hai cách ngang nhau (hơn Item-only chỉ ở 2/3 seed). Đóng góp chính là chỉ ra profile user do LLM viết không cần thiết; vector gộp từ sách giữ cơ chế phía user mà không tốn API.
- Profile sách có rò rỉ không?
  Profile sách mô tả nội dung sách, không chứa cặp user–sách nên không lộ đáp án trực tiếp. Chưa kiểm tra chi tiết, đã ghi ở hạn chế.
- Nếu thầy không tin kiểm tra rò rỉ?
  Item-only và vector gộp từ sách không dùng profile user mà vẫn đạt độ chính xác như RLMRec-Con, nên kết luận chính không phụ thuộc vào profile user.
- Vì sao báo cáo có E5 khi proposal chỉ có E1–E4?
  E5 là vòng lặp thứ hai: ablation E3 cho thấy profile user gần như không đóng góp, nên nhóm kiểm chứng xem có bỏ được không. Proposal là giả thuyết ban đầu, được điều chỉnh theo kết quả (Special Lecture 01, slide 20).
- Sao không chạy PopAlign, SemGraph?
  Ưu tiên kiểm chứng đầy đủ một đề xuất trên 3 seed. Hai hướng kia đã có code (notebook 17), để ở Future Work.
- Spearman tăng có phải tệ hơn?
  Sách được gợi ý đa dạng hơn nhưng số lần gợi ý vẫn xếp theo độ phổ biến, nên nhóm không kết luận chung là giảm Popularity Bias.
- 3 seed có đủ không?
  Chưa kiểm định thống kê. Xáo embedding và các chỉ số đuôi dài của E5 đúng chiều ở cả 3 seed.
- Vì sao xáo embedding còn tệ hơn LightGCN?
  Alignment kéo embedding đồ thị về ngữ nghĩa sai, làm nhiễu thông tin cộng tác.

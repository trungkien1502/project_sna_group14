# Proposal — phương pháp đề xuất cho báo cáo cuối kỳ

Tách riêng khỏi `notebooks/` và `src/`. Không sửa code RLMRec gốc: mỗi notebook tự clone RLMRec đúng commit `2241375` rồi chèn thay đổi lúc chạy. Kết quả lưu trên Google Drive, trong `Data_SNA_Group14/experiments/`, không ghi đè E1–E4.

Cách chạy chung: mở notebook trên Colab → Runtime → GPU (T4) → sửa `MEMBER` ở Cell 1 → Run all. Bị ngắt thì Run all lại, run đã xong được bỏ qua.

## 17 — Câu chuyện A: đưa gợi ý tới sách đuôi dài (`experiments/E5_proposal/`)

**Mục đích:** Midterm 2 cho thấy RLMRec-Con chưa gợi ý tới nhóm sách ít phổ biến nhất (G4–G5). Thử hai cách sửa:

| Cấu hình | Thay đổi |
|---|---|
| `con_pop_a05`, `con_pop_a10` | PopAlign: trọng số alignment phía sách tỷ lệ với (số tương tác + 1)^(-α), α = 0,5 và 1,0; trung bình trọng số giữ bằng 1 |
| `lgn_sem_k5`, `lgn_sem_k10`, `con_sem_k5`, `con_sem_k10` | SemGraph: thêm cạnh từ mỗi sách đuôi dài (80% ít phổ biến nhất) tới k sách gần nhất theo embedding ngữ nghĩa, trên LightGCN và RLMRec-Con |
| `lgn_rand_k10` | Đối chứng: cùng số cạnh nhưng nối ngẫu nhiên |
| `con_base`, `lgn_base` | Không đổi gì, seed 2023, để kiểm tra pipeline khớp E1 |

| MEMBER | Cấu hình | Số run |
|---|---|---|
| 1 | `con_base`, `con_pop_a05`, `con_pop_a10` | 7 |
| 2 | `lgn_base`, `lgn_sem_k5`, `lgn_sem_k10`, `lgn_rand_k10` | 10 |
| 3 | `con_sem_k5`, `con_sem_k10` | 6 |

**Kết quả:** `e5_summary.csv`, `e5_per_run.csv`, `e5_paired_vs_base.csv`, `e5_tradeoff_groups.png`.

## 18 — Câu chuyện B: có cần profile user do LLM viết? (`experiments/E6_user_profile/`)

**Mục đích:** thay vector profile user (LLM viết cho từng user, 11.000 lần gọi API) bằng trung bình vector ngữ nghĩa của các sách user đã đọc trong train. So với RLMRec-Con gốc, Item-only (bỏ hẳn phía user) và User-only; ba mô hình này lấy lại từ E1/E3, không chạy lại.

| Cấu hình | Thay đổi |
|---|---|
| `con_itemmean` | RLMRec-Con, vector user = trung bình vector các sách train (chuẩn hóa độ dài) |
| `con_base` | Không đổi gì, seed 2023, để kiểm tra pipeline khớp E1 |

MEMBER = 0 chạy hết 4 run (khoảng 40 phút). Muốn chia: 1 = `con_base` + seed 2023, 2 = seed 2024, 3 = seed 2025.

**Kết quả:** `user_vector_similarity.json`, `e6_summary.csv`, `e6_per_run.csv`, `e6_paired.csv`, `e6_user_profile.png`.

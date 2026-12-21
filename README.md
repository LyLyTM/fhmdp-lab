# fhmdp-lab

Phòng thí nghiệm số học chính xác cho **tối ưu policy trong MDP hữu hạn chân
trời**: policy iteration (PI) cải thiện đồng thời mọi giai đoạn và projected
policy gradient (PPG) với gradient chính xác, theo Hu, Yu & Xia,
*Policy Optimization in Finite-Horizon Markov Decision Processes*
([arXiv:2612.26733](https://arxiv.org/abs/2612.26733), nộp 16/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python. Các kiểm chứng cốt lõi chạy bằng
`fractions.Fraction` (chính xác tuyệt đối); các chạy dài (chân trời lớn,
nhiều vòng PPG) dùng float vì mẫu số chính xác tăng nhân theo giai đoạn —
mỗi bảng benchmark ghi rõ chế độ.

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 2–6: mô hình và DP ngược (Mục 2),
công thức hiệu hiệu năng Lemma 1 (1), PI đồng thời Algorithm 1, Theorem 1
(tối đa T vòng) và Theorem 2 (chi phí song song theo giai đoạn), gradient
policy Lemma 2 và dạng trực tiếp (3), điểm dừng bậc nhất Theorem 3, giả
thiết bao phủ Assumption 1 và Remark 3, cập nhật PPG, cận cải thiện
Lemma 3 (5), hội tụ đơn điệu/tuyến tính Theorem 4–6 (6)–(7), liên hệ
PPG–PI và cận theo gap Theorem 7, thí nghiệm tồn kho Mục 5. Chưa đọc các
phụ lục chứng minh A–J; các cận được cài đúng công thức in trong thân bài.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 23 test, ~3 giây
python3 benchmarks/bench_fhmdp.py            # 15 bảng, ~55 giây
```

Không cần cài đặt; `pyproject.toml` chỉ để đóng gói.

## Nội dung chính (`fhmdp_lab/core.py`)

- `MDP`, `evaluate`, `occupancy`, `optimal` (oracle DP ngược, kèm tập hành
  động tối ưu, gap tối thiểu Δ và ν của bài báo).
- `performance_difference` — đẳng thức Lemma 1 (1), kiểm chứng chính xác.
- `policy_iteration` — PI đồng thời Algorithm 1 (giữ incumbent khi hòa,
  đúng quy ước bài báo), kèm biến thể tuần tự xuôi/ngược và xử lý hòa.
- `ppg_step` / `ppg` — PPG tham số hóa trực tiếp, gradient chính xác
  ρ_t(s)·Q_t(s,a), chiếu simplex chính xác cho Fraction; trạng thái không
  được thăm (ρ=0) không bao giờ di chuyển.
- `lemma3_bound`, `theorem4_bound`, `theorem6_bound`, `theorem7_bound`,
  `lemma4_threshold` — các cận (5), (6) và Theorem 6/7 đúng công thức.
- `chain_mdp` — chuỗi xấu nhất tự dựng đạt cận T vòng của Theorem 1.
- `random_mdp` — MDP ngẫu nhiên hữu tỉ, tùy chọn trộn đều `mix` để bảo đảm
  bao phủ λ ≥ mix/S, tùy chọn chuyển thưa/xác định.
- `inventory_mdp` — tồn kho điều biến Markov kiểu Mục 5 (chi phí cố định
  K=8, đơn vị c=1, lưu kho h=0,1, thiếu hàng b=1; chi phí tính trên tồn kho
  thật, chỉ chuyển trạng thái bị cắt về lưới).
- Đối chứng: soft PI, exponentiated-gradient; đếm phép toán DP vs PI
  song song lý tưởng và ngưỡng K < TA/(T+A) của Corollary 1.

## Phát hiện chính (benchmark 15 bảng)

- **Cận T của PI là chặt, và J có thể đứng yên tới vòng cuối.** Chuỗi
  S=T+1 trạng thái (đi lên tốn ε, thưởng 1 chỉ khi bước T−1→T ở giai đoạn
  cuối): PI đồng thời cần đúng T vòng với mọi T=1..12, mỗi vòng sửa đúng
  một giai đoạn từ cuối, và J=0 suốt mọi vòng trước vòng cuối rồi nhảy
  thẳng lên J\*=1/2. Đơn điệu không có nghĩa là tiến bộ nhìn thấy được từ
  phân phối đầu.
- **MDP ngẫu nhiên thì PI xong trong ~3 vòng bất kể T.** T=5→100, vòng PI
  trung bình chỉ 2,08→3,00 (tối đa 4); tăng S/A cũng chỉ 2,00→3,00.
  Nhưng động học xác định làm PI chậm hẳn: trung bình 6,00 vòng (tối đa 8)
  ở T=20, gấp đôi bản ngẫu nhiên cùng cỡ — cấu trúc, không phải kích
  thước, mới đẩy PI về phía cận T.
- **Bảo đảm "k giai đoạn cuối tối ưu sau k vòng" rất lỏng trong thực tế:**
  một ví dụ chính xác T=9 đã có 8/9 giai đoạn tối ưu sau vòng đầu và xong
  ở vòng 2. PI tuần tự xuôi cần cùng số vòng như song song nhưng tốn gấp
  ~T lần đánh giá; tuần tự ngược một lượt chính là DP.
- **PPG đơn điệu với mọi bước, nhưng bước lớn thắng áp đảo.** Không vi
  phạm đơn điệu nào trong mọi lưới α=0,01..1000; α=1000 tới gap 1e-6
  trong ~12 vòng so với α=1 còn gap 0,022 sau 60 vòng. Giới hạn α→∞ là
  cải thiện greedy của PI trên các trạng thái được thăm, và khi hòa
  advantage PPG chia đều giữa các hành động greedy hòa nhau trong khi PI
  chọn một.
- **Bước đầu PPG thắng bước đầu PI là thật nhưng hiếm và nhỏ:** chỉ ở
  α=100 (12/40 MDP, biên thắng tối đa 0,020, biên trung bình vẫn âm),
  khớp hiện tượng Hình 2c của bài báo — tối đa hóa advantage cục bộ không
  tối đa hóa cải thiện toàn cục vì occupancy dịch chuyển.
- **Mất bao phủ giết PPG, và PPG tự làm mất bao phủ.** Trên chuỗi ε=0,1,
  policy "stay" là điểm dừng bậc nhất (residual đúng 0) mà gap tới 0,7
  (Remark 3). Khởi tạo đều vẫn bị kẹt nguyên gap từ T≥6 ở mọi α thử:
  policy trôi về stay, occupancy của các trạng thái cao sụp xuống, gradient
  tắt. Ngược lại trên MDP ngẫu nhiên dày, trộn bao phủ `mix` gần như không
  đổi kết quả — bao phủ chỉ là vấn đề khi cấu trúc tạo trạng thái khó tới.
- **Các cận lý thuyết lỏng nhiều bậc độ lớn.** Tỉ số thật/cận của Lemma 3
  có trung vị ~30 ở α nhỏ, ~3,3 ở α=100; cận một bước Theorem 4 (6) lỏng
  trung vị hàng nghìn lần; cận số vòng Theorem 6 cho 1e13–1e16 vòng trong
  khi thực tế vài chục; cận Theorem 7 luôn chạm trần T trong các cấu hình
  thử (λ nhỏ) trong khi PI thật xong ~2 vòng. Ngưỡng Lemma 4 gần như
  không bao giờ đạt trước khi policy đã tối ưu thật.
- **Residual điểm dừng là proxy gap rất tốt:** trên 240 policy ngẫu nhiên,
  gap/residual có trung vị ≈1,00 và tối đa 1,12, kể cả không trộn bao phủ.
- **Tồn kho:** PI cần 2/4/6 vòng khi T=5/10/20 (S=84, A=6); tỉ số chi phí
  song song lý tưởng so DP là 0,73/1,07/1,30 — với A nhỏ, PI song song
  *thua* DP theo chính cận của bài báo; lợi thế cần A lớn như thí nghiệm
  gốc. PPG α=10 cắt gap tồn kho 23,89→2,07 sau một vòng.
- **Bất biến chính xác:** cộng hằng số theo giai đoạn vào reward không đổi
  cập nhật PPG chút nào (chiếu bất biến dịch), nhân reward với β tương
  đương nhân bước α với β — đều kiểm chứng bằng đẳng thức Fraction.
  Đổi quy ước hòa sang "luôn chuyển" làm PI quay vòng vô hạn ngay cả khi
  mọi hành động đều tối ưu; quy ước giữ incumbent của bài báo là thiết yếu.
- **Đối chứng:** soft PI β nhỏ kẹt ở sàn entropy (gap 2,21 sau 40 vòng ở
  β=1); exponentiated-gradient ngang PPG ở cùng thang bước.

## English summary

Exact-rational laboratory for finite-horizon MDP policy optimization
(arXiv:2612.26733): simultaneous policy iteration, projected policy
gradient with exact gradients, the performance-difference identity, the
paper's Lemma 3 / Theorem 4 / 6 / 7 bounds, a worst-case chain attaining
the T-sweep PI bound with flat objective until the final sweep, coverage
failure trapping PPG at a suboptimal stationary point (even from a uniform
start for T≥6 on the chain), and a Markov-modulated inventory MDP in the
style of Section 5. Standard library only; 23 unit tests and a 15-table
benchmark (~55 s). Exact `Fraction` arithmetic for core checks, float for
long horizons, as noted per table.

## Giấy phép

MIT.

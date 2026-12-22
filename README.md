# querylen-lab — tối ưu query length trong lớp mã tiền tố Huffman tối ưu: sắp xếp lại cây là phần lớn, chọn phân phối độ dài là phần còn lại

Mô phỏng chính xác quy mô nhỏ bài toán của **Query-Length Optimization
for Optimal Prefix Codes in Random Access Storage** (Teng Lu, Xuan He,
Sian-Jheng Lin, Xiaohu Tang, Xiao Ma,
[arXiv:2612.35128](https://arxiv.org/abs/2612.35128), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo. Abstract công bố: mã Huffman tối ưu độ dài kỳ vọng không duy
nhất; khi truy cập ngẫu nhiên, bỏ qua một codeword chỉ cần biết độ dài
của nó, và độ dài đôi khi xác định được từ một tiền tố ngắn hơn codeword
đầy đủ — *query length* là số bit đầu tối thiểu xác định được độ dài.
Bài báo tối thiểu hoá query length kỳ vọng trong lớp mã đạt độ dài kỳ
vọng tối thiểu: cận dưới chặt + xây dựng xác định O(N) cho phân phối độ
dài cố định, liệt kê trạng thái rút gọn chính xác và tham lam O(N²) cho
việc chọn phân phối; trên 8 file corpus, query length trung bình giảm
15,8–39,6% so với Huffman thứ tự tạo, giữ nguyên độ dài kỳ vọng tối
thiểu (số liệu tác giả công bố, chưa tái lập ở đây).

Mô hình ở đây: cây nhị phân đầy đủ, lá là ký hiệu có trọng số dương
(`Fraction`, mọi kỳ vọng đều chính xác). Độ dài codeword `l_i` là độ sâu
lá; query length `q_i` là độ sâu của tổ tiên cao nhất mà cây con của nó
có mọi lá cùng độ sâu (mọi codeword bằng nhau thì `q_i = 0`). Mục tiêu
chính: tối thiểu `E[l]` (Huffman); mục tiêu phụ: tối thiểu `E[q]`.
Oracle chính xác bằng DP trên tập con ký hiệu (n ≤ 14) và census liệt kê
mọi cây có nhãn (n ≤ 8, 135.135 cây). Với phân phối độ dài cố định, lá
dài `l` có query `q` nằm trong một *khối đều* gồm `2^(l-q)` lá dài `l`;
phân rã nhị phân của số lượng từng độ dài, lá nặng nhất vào khối lớn
nhất, cho cận dưới của `E[q]` — và xây dựng khối trong lab **chạm đúng
cận dưới đó**: các khối tự chúng tạo thành mã tiền tố (tổng Kraft bằng
1) nên đặt gốc khối theo canonical rồi mở rộng thành cây con đầy đủ.
Chọn phân phối được tìm qua các biến thể phá hoà Huffman + restart hoà
ngẫu nhiên, mỗi phân phối giải chính xác bằng xây dựng khối.

## Phát hiện chính (quy mô nhỏ, kiểm chứng được)

- **Lớp Huffman tối ưu chứa tự do rất lớn, nhưng không phải lúc nào
  cũng có.** Census: trọng số Fibonacci và lệch mạnh `[50,25,12,6,4,2,1]`
  có đúng **1** cây tối ưu nên `E[q]` bị ép cứng (2,303 và 1,950, giảm
  0%). Ngược lại `[2,2,2,2,3,3,4,4]` có 882 cây tối ưu trên 3 phân phối
  độ dài, `E[q]` từ **0** (phân phối đều 3×8) tới 2,636 — cùng `E[l]=3`
  mà chi phí bỏ qua codeword chênh vô hạn theo tỉ lệ. Ca "text-ish"
  `[12,9,8,7,6,5,4,3]` chỉ có 1 phân phối tối ưu nhưng 45 cây, sắp xếp
  lại giảm `E[q]` 2,259 → 1,667 (**26,2%**); dyadic `[1,1,1,1,2,4,8]`
  giảm 2,111 → 1,556 (**26,3%**).
- **Heuristic khớp oracle, giảm trung bình 18,1%.** Trọng số nguyên
  ngẫu nhiên n=8–10, 30 ca: heuristic (phá hoà + restart + xây dựng
  khối) chạm đúng optimum DP **30/30**, giảm `E[q]` so với Huffman thứ
  tự tạo trung bình **18,1%**, tối đa 44,3%; Huffman thứ tự tạo tự nó
  đã tối ưu chỉ 7/30 ca. Đáng chú ý: với trọng số nguyên ngẫu nhiên,
  phân phối độ dài của chính Huffman thứ tự tạo đã là phân phối tối ưu
  cho query ở cả 30/30 ca — toàn bộ lợi ích nằm ở **sắp xếp lại cây
  trong cùng phân phối**, không cần chọn phân phối.
- **Chọn phân phối chỉ cắn khi hoà dyadic tái diễn.** Trọng số kiểu
  dyadic (luỹ thừa 2 / tập nhỏ nhiều hoà), 160 ca n=6–10: phân phối của
  Huffman thứ tự tạo dưới tối ưu ở **22/160 ca (13,8%)**, gap trung
  bình 0,022, ca tệ nhất `E[q]` 2,261 so với tối ưu 1,739 (gap 0,522)
  khi phân phối tối ưu `(2,3,3,3,3,4,4,4,5,5)` tạo khối đều lớn hơn
  phân phối creation `(2,3,3,3,4,4,4,4,4,4)`. Họ cấu trúc
  `[1×10,2,2,4,8]`: cố định phân phối `E[q]=1,923`, chọn phân phối
  xuống 1,538 (−20%) mà `E[l]` không đổi.
- **Cận dưới phân phối cố định chặt, và greedy hiển nhiên không chạm
  được.** Xây dựng khối chạm cận dưới **chính xác 120/120** ca (n tới
  256, ba họ trọng số) đồng thời giữ nguyên `E[l]`. Sắp xếp canonical
  cùng phân phối còn gap trung bình 0,124 (chặt 67/120), ghép cặp
  cluster tham lam gap 0,150 (chặt 57/120), cả hai tệ nhất 0,862 —
  canonical/cluster gom lá cùng độ dài nhưng không căn được biên khối
  như xây dựng khối.
- **Lợi ích tăng theo kích thước bảng chữ.** n=16 → 256, giảm `E[q]` so
  với creation: trọng số nguyên đều 32,1% → **61,4%**, Zipf 25,9% →
  **47,8%**, dyadic 22,0% → 34,5%. `E[q]` tối ưu gần như bão hoà
  (~2,4–3,2) trong khi `E[q]` của creation tăng theo log n (6,59 ở
  n=256 đều) — cây creation gần như không tạo khối đều nào cho lá nặng.
  Chọn phân phối đóng góp thêm chủ yếu ở họ dyadic (n=256: cố định
  2,615 → chọn 2,317); Zipf đóng góp 0 ở mọi n thử.
- **Đánh đổi độ dài–query có vách.** Text-ish: trả thêm 0,093 bit
  `E[l]` (+3,2%, tới cây đều độ dài 3) mua `E[q]` 1,667 → **0**. Một ký
  hiệu nặng `[100,1×7]`: muốn `E[q]=0` phải trả `E[l]` 1,187 → 3,000.
  Dyadic ties: query-first đạt `E[q]=1,167` ở `E[l]=2,944`, trong khi
  cây cân bằng nhất chỉ `E[q]=1,556` — cân bằng không phải tối ưu
  query. Biên Pareto đầy đủ trong benchmark bảng 6.
- **Bỏ qua codeword: creation gần như không tiết kiệm, tối ưu tiết kiệm
  thật.** Zipf n=64, mô phỏng bỏ qua 20.000 codeword: đọc theo query
  length của cây creation tốn 97,1% số bit đầy đủ (`E[q]=4,748` so
  `E[l]=4,893`), cây tối ưu chỉ 57,0% (`E[q]=2,789`, cùng `E[l]`,
  entropy 4,864).
- **Ước lượng trọng số sai làm hỏng query trước độ dài.** Nhiễu trọng
  số ±10%: `E[l]` chỉ phạt 0,0024 nhưng `E[q]` đã lệch 0,137 khỏi tối
  ưu thật; ±100%: phạt `E[l]` 0,413, lệch `E[q]` 1,020. Cấu trúc khối
  đều nhạy với hoà gần đúng hơn chi phí Huffman.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test, ~19 giây
python3 -m benchmarks.bench             # 8 bảng, ~72 giây
```

Thư viện chuẩn thuần (`fractions`, `heapq`, `random`). Mọi kỳ vọng là
`Fraction` chính xác; số thập phân trong README/benchmark là làm tròn
hiển thị.

## English summary

Exact small-scale reconstruction of query-length optimisation inside the
Huffman-optimal prefix-code class (arXiv:2612.35128, abstract only).
Subset-DP and full census oracles, a tight fixed-length-distribution
lower bound via binary block decomposition, and a block construction
attaining it exactly (120/120, n up to 256). The heuristic (Huffman
tie-breaking variants + random restarts, each distribution solved by
the block construction) matches the exact oracle on 30/30 random
instances, cutting expected query length by 18.1% on average versus
creation-order Huffman at n=8–10 and up to 61.4% at n=256, with expected
codeword length unchanged. Distribution selection only matters under
recurrent dyadic ties (13.8% of dyadic-style instances); for random
integer weights all gains come from rearranging the tree within the
creation-order length distribution. Canonical and greedy cluster
arrangements miss the bound by 0.12–0.15 on average.

## Giới hạn

Chỉ đọc abstract: thuật toán O(N)/O(N²) và số liệu corpus của bài báo
chưa được tái lập; xây dựng khối và cận dưới ở đây là tái dựng độc lập
từ định nghĩa, không khẳng định trùng chứng minh của bài báo. Oracle
chính xác giới hạn n ≤ 14 (DP tập con) và census n ≤ 8; ở n lớn,
heuristic chỉ tìm phân phối qua phá hoà Huffman nên có thể sót phân
phối tối ưu chưa được thăm. Quy ước `q_i = 0` khi mọi codeword bằng
nhau là hệ quả trực tiếp của định nghĩa "số bit đầu tối thiểu xác định
độ dài". Hướng v0.2: đọc toàn văn đối chiếu thuật toán chọn phân phối
thật, liệt kê trạng thái rút gọn chính xác cho n lớn hơn, giới hạn độ
dài codeword (length-limited Huffman) giao với tối ưu query, và chi phí
bỏ qua nhiều codeword liên tiếp khi vị trí bắt đầu không căn biên.

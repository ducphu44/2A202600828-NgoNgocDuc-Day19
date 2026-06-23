# LAB DAY 19 — Báo Cáo: Xây Dựng Hệ Thống GraphRAG

## 1. Thông Tin Sinh Viên
- **Họ và tên:** [Ngô Ngọc Đức]
- **MSSV:** [2A202600828]
- **Ngày thực hiện:** 23/06/2026

---

## 2. Tổng Quan Pipeline

```
dataset/ (70 docs)
    │
    ▼  [step1_extraction.py]
knowledge_graph.json  ←  LLM (gpt-4o-mini) trích xuất entities + triples
    │
    ▼  [step2_graph_build.py]
graph.pkl  ←  NetworkX DiGraph + Deduplication + Visualization
    │
    ▼  [step3_querying.py]
GraphRAG Answers  ←  2-hop traversal + LLM synthesis
    │
    ▼  [step4_evaluation.py]
Comparison Results  ←  Flat RAG (TF-IDF) vs GraphRAG
```

---

## 3. Kết Quả Indexing (Bước 1)

| Chỉ số | Giá trị |
|--------|---------|
| Tài liệu xử lý | **70 docs** |
| Entities tìm được | **591** |
| Triples (quan hệ) | **927** |
| Duplicates đã xóa | **57** |
| Model sử dụng | gpt-4o-mini |
| Thời gian indexing | ~13 phút |

### Ví dụ Triples trích xuất được:
```
(United States, FOUNDED_IN, 2010)
(ZEV regulations, SUPPORTED_BY, States)
(Inflation Reduction Act, PROVIDED, Tax Credits For Electric Vehicles)
(Tesla, COMPETED_WITH, BYD)
(Tesla, COMPETED_WITH, Ford)
```

---

## 4. Kết Quả Graph (Bước 2)

| Chỉ số | Giá trị |
|--------|---------|
| Số nodes (thực thể) | **1,199** |
| Số edges (quan hệ) | **904** |
| Connected components | **352** |
| Graph density | **0.0006** |
| Hub node #1 | **China** (degree=55) |
| Hub node #2 | **Electric Vehicles** (degree=36) |
| Hub node #3 | **Tesla** (degree=27) |
| Hub node #4 | **United States** (degree=27) |
| Hub node #5 | **Energy** (degree=22) |

**Top relations phổ biến nhất:**

| Relation | Count |
|----------|-------|
| LOCATED_IN | 59 |
| INCREASED_BY | 50 |
| COMPETED_WITH | 49 |
| SUPPORTED_BY | 43 |
| FOUNDED_IN | 33 |

**Nhận xét về đồ thị:** Đồ thị có 352 connected components, cho thấy dữ liệu khá phân tán theo chủ đề. Các hub node chính là China, Electric Vehicles, Tesla — phản ánh đúng nội dung dataset về thị trường EV. Density thấp (0.0006) là bình thường với knowledge graph từ văn bản thực tế.

---

## 5. Kết Quả So Sánh (Bước 4)

| ID | Loại | Flat (s) | Flat⭐ | Graph (s) | Graph⭐ | Winner |
|----|------|---------|-------|----------|--------|--------|
| Q1 | multi-hop | 10.6 | ⭐⭐⭐⭐⭐ 5/5 | 12.4 | ⭐⭐ 2/5 | 🏆 **Flat RAG** |
| Q2 | causal-chain | 5.9 | ⭐⭐⭐⭐⭐ 5/5 | 15.3 | ⭐⭐⭐ 3/5 | 🏆 **Flat RAG** |
| Q3 | policy-impact | 18.9 | ⭐⭐⭐⭐ 4/5 | 9.6 | ⭐⭐⭐⭐ 4/5 | 🏆 **GraphRAG** (nhanh 2x) |
| Q4 | aggregation | 13.5 | ⭐⭐⭐⭐ 4/5 | 5.6 | ⭐⭐⭐ 3/5 | 🏆 **Flat RAG** |
| Q5 | reasoning | 8.5 | ⭐⭐⭐⭐ 4/5 | 8.4 | ⭐⭐⭐⭐⭐ 5/5 | 🏆 **GraphRAG** |
| **Tổng** | | | **22/25** | | **17/25** | **Flat RAG 3-2** |

*(Thang điểm 1–5: 1=Rất kém, 3=Chấp nhận, 5=Xuất sắc)*

---

## 5.1. Mở Rộng: Benchmark 20 Câu Hỏi
Bảng đánh giá trên tập 20 câu hỏi đa dạng, chấm điểm tự động bằng LLM-as-a-Judge (gpt-4o-mini).

| ID | Loại | Câu hỏi (tóm tắt) | Flat⭐ | Graph⭐ | Winner |
|:--:|:----:|:------------------|:------:|:-------:|:------:|
| Q01 | 🔗 multi-hop | Những hãng xe nào đạt tăng trưởng EV trên 50%... | ⭐ 4/5 | ⭐ 2/5 | 🏆 **Flat** |
| Q02 | 🔗 multi-hop | BYD có mối quan hệ gì với Tesla và thị trường... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q03 | 🔗 multi-hop | Cadillac tăng trưởng doanh số EV như thế nào ... | ⭐ 5/5 | ⭐ 1/5 | 🏆 **Flat** |
| Q04 | ⛓️ causal-chain | ZEV regulations liên quan gì đến số lượng mẫu... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q05 | ⛓️ causal-chain | Giá xe điện giảm ảnh hưởng thế nào đến quyết ... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q06 | ⛓️ causal-chain | Cơ sở hạ tầng sạc điện ảnh hưởng thế nào đến... | ⭐ 4/5 | ⭐ 2/5 | 🏆 **Flat** |
| Q07 | 📜 policy-impact | Inflation Reduction Act ảnh hưởng thế nào đến... | ⭐ 5/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q08 | 📜 policy-impact | Chính sách thuế tín dụng tác động ra sao đến... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q09 | 📜 policy-impact | Các quy định phát thải của Mỹ ảnh hưởng thế... | ⭐ 4/5 | ⭐ 1/5 | 🏆 **Flat** |
| Q10 | 📊 aggregation | Các chính sách hỗ trợ EV nào được áp dụng... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q11 | 📊 aggregation | Các bang nào ở Mỹ có thị phần EV cao nhất... | ⭐ 4/5 | ⭐ 2/5 | 🏆 **Flat** |
| Q12 | 📊 aggregation | Những yếu tố nào quyết định tỷ lệ EV adoption... | ⭐ 4/5 | ⭐ 1/5 | 🏆 **Flat** |
| Q13 | 🧠 reasoning | Tại sao giá trung bình xe Tesla giảm nhưng do... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q14 | 🧠 reasoning | Tại sao tốc độ tăng trưởng EV ở Mỹ đang chậm ... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q15 | 🧠 reasoning | Tại sao các hãng xe luxury lại có tốc độ... | ⭐ 4/5 | ⭐ 3/5 | 🏆 **Flat** |
| Q16 | 📌 factual | Thị phần EV của Tesla trong Q1 2024 là bao... | ⭐ 4/5 | ⭐ 2/5 | 🏆 **Flat** |
| Q17 | 📌 factual | Số lượng trạm sạc công cộng ở Mỹ là bao... | ⭐ 4/5 | ⭐ 2/5 | 🏆 **Flat** |
| Q18 | 📌 factual | Giá trung bình của một xe điện mới tại Mỹ... | ⭐ 2/5 | ⭐ 2/5 | 🤝 **Tie** |
| Q19 | ⚖️ comparison | So sánh tốc độ tăng trưởng EV giữa các bang... | ⭐ 4/5 | ⭐ 2/5 | 🏆 **Flat** |
| Q20 | ⚖️ comparison | So sánh chi phí sở hữu xe điện và xe xăng... | ⭐ 4/5 | ⭐ 1/5 | 🏆 **Flat** |

**Tổng điểm:** Flat RAG 80/100 (thắng 19), GraphRAG 45/100, Hòa 1. Flat RAG thắng áp đảo do dataset chủ yếu chứa các số liệu chi tiết mà cấu trúc TF-IDF tìm kiếm dễ dàng hơn là Knowledge Graph ( vốn chỉ có quan hệ thực thể, không chứa thuộc tính số).

---

## 6. Phân Tích: Khi GraphRAG Vượt Trội Flat RAG

### Trường hợp 1: Q3 — Inflation Reduction Act & Leasing (policy-impact)
- **Flat RAG (18.9s):** Trả lời dài nhưng lan man, lấy nhiều thông tin không liên quan trực tiếp đến leasing
- **GraphRAG (9.6s):** Nhanh hơn gần 2x, tập trung chính xác vào node "Inflation Reduction Act" → các edges PROVIDED, ACCELERATED → trả lời súc tích và chính xác hơn
- **Giải thích:** GraphRAG đi thẳng vào node IRA và duyệt 8 triples liên quan, không bị "nhiễu" bởi các đoạn văn không liên quan như Flat RAG

### Trường hợp 2: Q5 — Tesla giá giảm nhưng doanh số không tăng (reasoning)
- **Flat RAG (8.5s):** Trả lời theo kiểu liệt kê lý do chung chung
- **GraphRAG (8.4s):** Dùng được 40 triples (2 nodes: Tesla + EV market), trích dẫn chính xác "Aggressive Price Reductions" từ graph — thông tin có nguồn gốc rõ ràng từ document gốc
- **Giải thích:** GraphRAG trace được chuỗi nhân quả: Tesla price cut → không tăng sales → nguyên nhân từ market dynamics

---

## 7. Phân Tích Chi Phí

| Hạng mục | Thời gian | Ước tính token |
|----------|-----------|---------------|
| Indexing 70 docs (Step 1) | ~13 phút | ~150,000 tokens |
| Step 4: 5 câu hỏi × 2 hệ thống | ~5 phút | ~20,000 tokens |
| **Tổng** | ~18 phút | **~170,000 tokens** |

**Ước tính chi phí (gpt-4o-mini: $0.15/1M input, $0.60/1M output):**
- Input: 130,000 tokens × $0.15/1M ≈ **$0.02**
- Output: 40,000 tokens × $0.60/1M ≈ **$0.024**
- **Tổng ≈ $0.044** (~1,100 VND)

---

## 8. Kết Luận

### Khi nào dùng GraphRAG?
- Câu hỏi yêu cầu **suy luận đa bước** (multi-hop): "A liên quan đến B, B ảnh hưởng đến C?"
- Cần **truy xuất theo quan hệ** rõ ràng (ai cạnh tranh với ai, chính sách nào ảnh hưởng gì)
- Dataset có **nhiều thực thể kết nối phức tạp** (knowledge-heavy domain)

### Khi nào Flat RAG là đủ?
- Câu hỏi **đơn giản, tìm kiếm trực tiếp** thông tin trong một đoạn văn
- Không có ngân sách time/cost để xây graph (indexing tốn 13 phút, ~$0.02)
- Dataset thay đổi thường xuyên (graph cần rebuild liên tục)

### Nhận xét:
GraphRAG cho thấy ưu thế rõ ràng ở các câu hỏi reasoning và policy-impact, đặc biệt khi cần trace chuỗi quan hệ qua nhiều nodes. Tuy nhiên, với câu hỏi Q1 (multi-hop tìm số liệu cụ thể), Flat RAG lại tốt hơn vì số liệu chính xác nằm trực tiếp trong văn bản, không phải trong quan hệ giữa các entities.

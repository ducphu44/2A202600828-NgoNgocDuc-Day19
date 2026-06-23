"""
=============================================================
LAB DAY 19 — BƯỚC 4: So sánh & Đánh giá (Flat RAG vs GraphRAG)
=============================================================
Chạy 5 câu hỏi benchmark trên cả 2 hệ thống:
  - Flat RAG: TF-IDF vector search (không cần API cho retrieval)
  - GraphRAG: 2-hop graph traversal

Output: evaluation_results.json, evaluation_table.txt, comparison_chart.png

Chạy: python step4_evaluation.py
"""

import os
import json
import time
import pickle
import math
import re
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv
import openai
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

from step3_querying import GraphRAGQuerier

load_dotenv()

DATASET_DIR = "./dataset"
GRAPH_FILE  = "graph.pkl"
MODEL       = "gpt-4o-mini"

# ============================================================
# 5 CÂU HỎI BENCHMARK (multi-hop, phức tạp)
# ============================================================
BENCHMARK_QUESTIONS = [
    {
        "id": "Q1",
        "question": "Những hãng xe nào đạt tăng trưởng EV trên 50% trong Q1 2024, và họ cạnh tranh với Tesla như thế nào?",
        "type": "multi-hop",
        "note": "Cần kết nối: tăng trưởng doanh số → hãng xe → quan hệ cạnh tranh với Tesla",
    },
    {
        "id": "Q2",
        "question": "ZEV regulations liên quan gì đến số lượng mẫu xe EV có sẵn và thị phần bán hàng?",
        "type": "causal-chain",
        "note": "Cần: ZEV → model availability → market share",
    },
    {
        "id": "Q3",
        "question": "Inflation Reduction Act ảnh hưởng thế nào đến việc leasing xe điện và ai được hưởng lợi?",
        "type": "policy-impact",
        "note": "Cần: IRA → leasing → $7500 incentive → buyers",
    },
    {
        "id": "Q4",
        "question": "Các chính sách hỗ trợ EV nào được áp dụng tại các khu vực đô thị có tỷ lệ EV cao nhất?",
        "type": "aggregation",
        "note": "Cần: top metro areas → policy actions → incentives",
    },
    {
        "id": "Q5",
        "question": "Tại sao giá trung bình xe Tesla giảm nhưng doanh số vẫn không tăng trong Q1 2024?",
        "type": "reasoning",
        "note": "Cần: Tesla price → Tesla sales → market demand factors",
    },
]


# ============================================================
# FLAT RAG — Dùng TF-IDF (không cần thêm API, không cần ChromaDB)
# ============================================================
class FlatRAG:
    """
    Flat RAG đơn giản dùng TF-IDF + cosine similarity.
    
    Giải thích TF-IDF:
    - TF (Term Frequency): Từ xuất hiện bao nhiêu lần trong đoạn văn?
    - IDF (Inverse Document Frequency): Từ đó có hiếm không (quan trọng hơn)?
    - Kết hợp: Tìm các đoạn văn chứa những từ quan trọng nhất của câu hỏi
    
    So sánh với GraphRAG:
    - Flat RAG tìm theo "giống nhau về từ ngữ"
    - GraphRAG tìm theo "kết nối tri thức"
    """

    def __init__(self, dataset_dir: str = DATASET_DIR):
        self.client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.chunks: list[str] = []
        self.chunk_ids: list[str] = []
        self.tfidf_matrix: list[dict] = []
        self.vocab: dict[str, float] = {}

        self._load_and_index(dataset_dir)

    def _tokenize(self, text: str) -> list[str]:
        """Tách từ đơn giản: lowercase + bỏ ký tự đặc biệt."""
        return re.findall(r"\b[a-z]{2,}\b", text.lower())

    def _load_and_index(self, dataset_dir: str):
        """Load tài liệu và tính TF-IDF."""
        print("📦 Flat RAG: Đang index tài liệu...")
        dataset_path = Path(dataset_dir)

        raw_chunks: list[list[str]] = []  # List of token lists

        for txt_file in sorted(dataset_path.glob("doc_*.txt"),
                               key=lambda p: int(p.stem.split("_")[1])):
            with open(txt_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Lấy Full Content
            if "Full Content:" in content:
                full = content.split("Full Content:")[1].strip()
            else:
                full = content

            # Chia thành chunks 600 ký tự
            for i in range(0, min(len(full), 4000), 600):
                chunk = full[i : i + 600].strip()
                if len(chunk) > 100:
                    self.chunks.append(chunk)
                    self.chunk_ids.append(f"{txt_file.stem}_c{i//600}")
                    raw_chunks.append(self._tokenize(chunk))

        # Tính IDF
        N = len(raw_chunks)
        df: Counter = Counter()
        for tokens in raw_chunks:
            for word in set(tokens):
                df[word] += 1

        self.vocab = {w: math.log((N + 1) / (cnt + 1)) + 1
                      for w, cnt in df.items()}

        # Tính TF-IDF vector cho mỗi chunk
        for tokens in raw_chunks:
            tf: Counter = Counter(tokens)
            total = len(tokens) or 1
            vec = {w: (cnt / total) * self.vocab.get(w, 0)
                   for w, cnt in tf.items()}
            self.tfidf_matrix.append(vec)

        print(f"  ✅ Indexed {len(self.chunks)} chunks từ {dataset_dir}/")

    def _cosine_sim(self, vec_a: dict, vec_b: dict) -> float:
        """Tính cosine similarity giữa 2 TF-IDF vector."""
        dot = sum(vec_a.get(w, 0) * v for w, v in vec_b.items())
        norm_a = math.sqrt(sum(v**2 for v in vec_a.values())) or 1e-9
        norm_b = math.sqrt(sum(v**2 for v in vec_b.values())) or 1e-9
        return dot / (norm_a * norm_b)

    def query(self, question: str, top_k: int = 5) -> str:
        """
        Flat RAG query:
        1. Tính TF-IDF vector của câu hỏi
        2. Tìm top-k chunks giống nhất
        3. Gửi cho LLM để trả lời
        """
        # Query vector
        query_tokens = self._tokenize(question)
        tf: Counter = Counter(query_tokens)
        total = len(query_tokens) or 1
        query_vec = {w: (cnt / total) * self.vocab.get(w, 0)
                     for w, cnt in tf.items()}

        # Tính similarity
        scores = [(i, self._cosine_sim(query_vec, chunk_vec))
                  for i, chunk_vec in enumerate(self.tfidf_matrix)]
        scores.sort(key=lambda x: x[1], reverse=True)

        # Lấy top-k
        top_chunks = [self.chunks[i] for i, _ in scores[:top_k]]
        context = "\n\n---\n\n".join(top_chunks)

        prompt = f"""Dựa vào các đoạn văn bản sau, hãy trả lời câu hỏi một cách chi tiết:

{context}

Câu hỏi: {question}

Trả lời:"""

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return response.choices[0].message.content


# ============================================================
# EVALUATION PIPELINE
# ============================================================
def run_evaluation():
    """So sánh Flat RAG và GraphRAG trên 5 câu hỏi benchmark."""

    print(f"\n{'='*60}")
    print("  BƯỚC 4: ĐÁNH GIÁ — Flat RAG vs GraphRAG")
    print(f"{'='*60}\n")

    # Khởi tạo hai hệ thống
    print("🔧 Khởi tạo Flat RAG...")
    flat_rag = FlatRAG(DATASET_DIR)

    print("\n🔧 Khởi tạo GraphRAG...")
    graph_rag = GraphRAGQuerier(GRAPH_FILE)

    results = []

    for q_item in BENCHMARK_QUESTIONS:
        question = q_item["question"]
        print(f"\n{'─'*60}")
        print(f"📋 {q_item['id']} ({q_item['type']}): {question}")
        print(f"{'─'*60}")

        # ── Flat RAG ──
        print("  [Flat RAG] Đang xử lý...")
        t_start = time.time()
        flat_answer = flat_rag.query(question)
        flat_time = time.time() - t_start

        # ── GraphRAG ──
        print("  [GraphRAG] Đang xử lý...")
        t_start = time.time()
        graph_result = graph_rag.query(question, verbose=False)
        graph_time = time.time() - t_start
        graph_answer = graph_result["answer"]

        # In preview
        print(f"\n  📦 Flat RAG  ({flat_time:.1f}s):")
        print(f"     {flat_answer[:200].strip()}...")
        print(f"\n  🕸️  GraphRAG ({graph_time:.1f}s):")
        print(f"     {graph_answer[:200].strip()}...")

        results.append({
            "question_id":       q_item["id"],
            "question":          question,
            "type":              q_item["type"],
            "note":              q_item["note"],
            "flat_rag_answer":   flat_answer,
            "flat_rag_time_s":   round(flat_time, 2),
            "graph_rag_answer":  graph_answer,
            "graph_rag_time_s":  round(graph_time, 2),
            "graph_nodes_found": graph_result["found_nodes"],
            "graph_triples_used": graph_result["num_triples"],
            # Sinh viên tự điền sau khi đọc kết quả:
            "flat_rag_score_1_5":  None,   # 1=rất kém, 5=rất tốt
            "graph_rag_score_1_5": None,   # 1=rất kém, 5=rất tốt
            "winner":              None,   # "flat", "graph", "tie"
            "analysis":            "",     # Nhận xét của sinh viên
        })

        time.sleep(0.5)

    # ── Lưu JSON ──
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Kết quả đã lưu: evaluation_results.json")

    # ── In bảng so sánh ──
    _print_comparison_table(results)

    # ── Vẽ chart ──
    _plot_comparison_chart(results)

    return results


def _print_comparison_table(results: list[dict]):
    """In bảng so sánh ra terminal và file txt."""
    header = (
        f"\n{'='*70}\n"
        f"  BẢNG SO SÁNH: Flat RAG vs GraphRAG\n"
        f"{'='*70}\n"
        f"{'ID':<5} {'Type':<16} {'Flat(s)':<9} {'Graph(s)':<9} {'Nodes':<6} {'Triples'}\n"
        f"{'─'*70}"
    )
    print(header)

    table_lines = [header]
    for r in results:
        row = (
            f"{r['question_id']:<5} "
            f"{r['type']:<16} "
            f"{r['flat_rag_time_s']:<9} "
            f"{r['graph_rag_time_s']:<9} "
            f"{len(r['graph_nodes_found']):<6} "
            f"{r['graph_triples_used']}"
        )
        print(row)
        table_lines.append(row)

    footer = f"{'─'*70}\n* Điền score (1-5) và winner vào evaluation_results.json"
    print(footer)
    table_lines.append(footer)

    with open("evaluation_table.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(table_lines))
    print(f"\n📄 Bảng so sánh đã lưu: evaluation_table.txt")


def _plot_comparison_chart(results: list[dict]):
    """Vẽ biểu đồ so sánh thời gian và số triples."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0D1117")

    q_ids    = [r["question_id"] for r in results]
    flat_t   = [r["flat_rag_time_s"] for r in results]
    graph_t  = [r["graph_rag_time_s"] for r in results]
    triples  = [r["graph_triples_used"] for r in results]
    nodes    = [len(r["graph_nodes_found"]) for r in results]

    x = range(len(q_ids))
    width = 0.35

    # Chart 1: Thời gian xử lý
    ax1 = axes[0]
    ax1.set_facecolor("#161B22")
    bars1 = ax1.bar([i - width/2 for i in x], flat_t,
                    width, label="Flat RAG", color="#3498DB", alpha=0.85)
    bars2 = ax1.bar([i + width/2 for i in x], graph_t,
                    width, label="GraphRAG", color="#E74C3C", alpha=0.85)
    ax1.set_xlabel("Câu hỏi", color="white")
    ax1.set_ylabel("Thời gian (giây)", color="white")
    ax1.set_title("Thời gian xử lý (giây)", color="white", fontweight="bold")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(q_ids, color="white")
    ax1.tick_params(colors="white")
    ax1.legend(facecolor="#1A1A2E", labelcolor="white")
    ax1.spines[:].set_color("#333333")

    # Chart 2: Graph context (triples & nodes)
    ax2 = axes[1]
    ax2.set_facecolor("#161B22")
    ax2.bar([i - width/2 for i in x], triples, width,
            label="Triples used", color="#27AE60", alpha=0.85)
    ax2.bar([i + width/2 for i in x], [n * 5 for n in nodes], width,
            label="Nodes found (×5)", color="#F39C12", alpha=0.85)
    ax2.set_xlabel("Câu hỏi", color="white")
    ax2.set_ylabel("Số lượng", color="white")
    ax2.set_title("GraphRAG Context: Nodes & Triples", color="white", fontweight="bold")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(q_ids, color="white")
    ax2.tick_params(colors="white")
    ax2.legend(facecolor="#1A1A2E", labelcolor="white")
    ax2.spines[:].set_color("#333333")

    plt.suptitle("LAB DAY 19 — Flat RAG vs GraphRAG Evaluation",
                 color="white", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("comparison_chart.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    print(f"📊 Biểu đồ so sánh đã lưu: comparison_chart.png")


if __name__ == "__main__":
    run_evaluation()

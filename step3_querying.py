"""
=============================================================
LAB DAY 19 — BƯỚC 3: GraphRAG Querying (Truy vấn đồ thị)
=============================================================
Nhận câu hỏi → extract entities → tìm nodes → traverse 2-hop
→ textualize context → gửi LLM → trả lời có reasoning.

Chạy: python step3_querying.py
"""

import os
import json
import pickle
import networkx as nx
from dotenv import load_dotenv
import openai

load_dotenv()

GRAPH_FILE  = "graph.pkl"
MODEL       = "gpt-4o-mini"


# ============================================================
# CLASS GRAPHRAG QUERIER
# ============================================================
class GraphRAGQuerier:
    """
    Pipeline truy vấn GraphRAG hoàn chỉnh.

    Luồng xử lý:
    Câu hỏi → [Extract Entities] → [Find Nodes in Graph]
            → [2-hop Traversal] → [Textualize Context]
            → [LLM Generate Answer] → Câu trả lời
    """

    def __init__(self, graph_path: str = GRAPH_FILE):
        if not os.path.exists(graph_path):
            raise FileNotFoundError(
                f"❌ Không tìm thấy {graph_path}. Hãy chạy step2_graph_build.py trước!"
            )

        with open(graph_path, "rb") as f:
            self.G: nx.DiGraph = pickle.load(f)

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("❌ Không có OPENAI_API_KEY trong .env!")
        self.client = openai.OpenAI(api_key=api_key)

        # Cache tên nodes (viết thường) để tìm kiếm nhanh
        self.node_names_lower = {n.lower(): n for n in self.G.nodes()}

        print(f"✅ GraphRAG Querier sẵn sàng")
        print(f"   Graph: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")

    # ----------------------------------------------------------
    # Bước A: Trích xuất thực thể từ câu hỏi
    # ----------------------------------------------------------
    def extract_query_entities(self, query: str) -> list[str]:
        """
        Dùng LLM tìm các tên riêng (entity) trong câu hỏi người dùng.
        
        Ví dụ:
          Input:  "Tesla cạnh tranh với BMW như thế nào?"
          Output: ["Tesla", "BMW"]
        """
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Trả về JSON: {\"entities\": [\"name1\", \"name2\", ...]}. "
                               "Chỉ liệt kê tên riêng (công ty, người, sản phẩm, tổ chức).",
                },
                {
                    "role": "user",
                    "content": f"Tìm tất cả tên riêng trong câu hỏi này:\n{query}",
                },
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        return result.get("entities", [])

    # ----------------------------------------------------------
    # Bước B: Tìm node trong graph (fuzzy matching)
    # ----------------------------------------------------------
    def find_node(self, entity: str) -> str | None:
        """
        Tìm node trong graph khớp với entity từ câu hỏi.
        
        Chiến lược (theo thứ tự ưu tiên):
        1. Khớp chính xác (exact match)
        2. Partial match: entity chứa trong tên node
        3. Partial match: tên node chứa trong entity
        """
        entity_lower = entity.strip().lower()

        # 1. Exact match
        if entity_lower in self.node_names_lower:
            return self.node_names_lower[entity_lower]

        # Title case exact match
        entity_title = entity.strip().title()
        if entity_title in self.G:
            return entity_title

        # 2. Partial match
        for node_lower, node_original in self.node_names_lower.items():
            if entity_lower in node_lower or node_lower in entity_lower:
                return node_original

        return None  # Không tìm thấy

    # ----------------------------------------------------------
    # Bước C: Traverse đồ thị 2-hop
    # ----------------------------------------------------------
    def traverse_2hop(self, start_node: str) -> list[dict]:
        """
        Duyệt đồ thị từ start_node trong phạm vi 2 bước nhảy (2-hop).

        Giải thích 2-hop:
        - 1-hop: Tất cả nodes kết nối trực tiếp với start_node
                 → Biết start_node quan hệ gì với ai?
        - 2-hop: Tất cả nodes kết nối với các 1-hop nodes
                 → Biết "bạn của bạn" start_node là ai?

        Đây chính là điểm mạnh của GraphRAG so với Flat RAG:
        có thể trả lời câu hỏi cần suy luận qua nhiều bước.
        """
        context_triples = []

        if start_node not in self.G:
            return context_triples

        # === 1-HOP: Outgoing edges (start → neighbor) ===
        for _, neighbor, edge_data in self.G.out_edges(start_node, data=True):
            context_triples.append({
                "subject":  start_node,
                "relation": edge_data.get("relation", "RELATED_TO"),
                "object":   neighbor,
                "hop":      1,
                "source":   edge_data.get("source_doc", "?"),
            })

        # === 1-HOP: Incoming edges (neighbor → start) ===
        for neighbor, _, edge_data in self.G.in_edges(start_node, data=True):
            context_triples.append({
                "subject":  neighbor,
                "relation": edge_data.get("relation", "RELATED_TO"),
                "object":   start_node,
                "hop":      1,
                "source":   edge_data.get("source_doc", "?"),
            })

        # === 2-HOP: Neighbors của neighbors ===
        one_hop_nodes = set(
            [t["object"] for t in context_triples if t["hop"] == 1]
            + [t["subject"] for t in context_triples if t["hop"] == 1]
        )
        one_hop_nodes.discard(start_node)

        for neighbor in one_hop_nodes:
            # Giới hạn 5 edges/neighbor để không làm context quá dài
            for _, n2, edge_data in list(self.G.out_edges(neighbor, data=True))[:5]:
                if n2 != start_node:
                    context_triples.append({
                        "subject":  neighbor,
                        "relation": edge_data.get("relation", "RELATED_TO"),
                        "object":   n2,
                        "hop":      2,
                        "source":   edge_data.get("source_doc", "?"),
                    })

        return context_triples

    # ----------------------------------------------------------
    # Bước D: Chuyển triples → đoạn văn có nghĩa (Textualization)
    # ----------------------------------------------------------
    def textualize(self, triples: list[dict], query_nodes: list[str]) -> str:
        """
        Chuyển danh sách triples dạng máy → đoạn văn mà LLM hiểu được.
        
        Tại sao cần bước này?
        LLM hiểu văn bản tốt hơn danh sách tuple. Việc format đẹp
        giúp LLM sinh ra câu trả lời chất lượng hơn.
        """
        if not triples:
            return "Không tìm thấy thông tin liên quan trong Knowledge Graph."

        lines = [
            "=== THÔNG TIN TỪ KNOWLEDGE GRAPH ===",
            f"(Tìm kiếm xung quanh: {', '.join(query_nodes)})\n",
        ]

        hop1 = [t for t in triples if t["hop"] == 1]
        hop2 = [t for t in triples if t["hop"] == 2]

        if hop1:
            lines.append("📍 Quan hệ trực tiếp (1-hop):")
            for t in hop1:
                lines.append(f"  • {t['subject']} --[{t['relation']}]--> {t['object']}")

        if hop2:
            lines.append("\n🔗 Quan hệ mở rộng (2-hop):")
            for t in hop2[:25]:  # Giới hạn 25 để tránh context quá dài
                lines.append(f"  • {t['subject']} --[{t['relation']}]--> {t['object']}")

        return "\n".join(lines)

    # ----------------------------------------------------------
    # Pipeline chính: query()
    # ----------------------------------------------------------
    def query(self, question: str, verbose: bool = True) -> dict:
        """
        Trả lời câu hỏi bằng GraphRAG.
        
        Returns:
            dict với keys: answer, found_nodes, num_triples, context
        """
        if verbose:
            print(f"\n{'─'*55}")
            print(f"🔍 Câu hỏi: {question}")
            print(f"{'─'*55}")

        # A: Extract entities
        entities = self.extract_query_entities(question)
        if verbose:
            print(f"  [A] Entities trong câu hỏi: {entities}")

        # B: Tìm nodes
        found_nodes = []
        for entity in entities:
            node = self.find_node(entity)
            if node:
                found_nodes.append(node)
                if verbose:
                    print(f"  [B] '{entity}' → node: '{node}' ✓")
            else:
                if verbose:
                    print(f"  [B] '{entity}' → Không tìm thấy trong graph ✗")

        # C: Traverse 2-hop
        all_triples = []
        for node in found_nodes:
            triples = self.traverse_2hop(node)
            all_triples.extend(triples)

        if verbose:
            print(f"  [C] Thu thập được {len(all_triples)} triples "
                  f"({len([t for t in all_triples if t['hop']==1])} hop-1, "
                  f"{len([t for t in all_triples if t['hop']==2])} hop-2)")

        # D: Textualize
        context = self.textualize(all_triples, found_nodes)

        # E: Hỏi LLM
        prompt = f"""{context}

Dựa vào thông tin Knowledge Graph ở trên, hãy trả lời câu hỏi sau một cách chi tiết và có dẫn chứng cụ thể. Chỉ dùng thông tin được cung cấp, không bịa đặt:

Câu hỏi: {question}"""

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Bạn là chuyên gia phân tích dữ liệu. Trả lời dựa trên thông tin Knowledge Graph được cung cấp. Nếu không có đủ thông tin, hãy nói rõ điều đó.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )

        answer = response.choices[0].message.content

        if verbose:
            print(f"\n💡 GraphRAG Answer:\n{answer}\n")

        return {
            "question":    question,
            "found_nodes": found_nodes,
            "num_triples": len(all_triples),
            "context":     context,
            "answer":      answer,
        }


# ============================================================
# DEMO CHẠY THỬ
# ============================================================
if __name__ == "__main__":
    querier = GraphRAGQuerier()

    demo_questions = [
        "Tesla đang có những đối thủ cạnh tranh nào trong thị trường EV?",
        "ZEV regulations ảnh hưởng thế nào đến sự phát triển thị trường xe điện?",
        "Inflation Reduction Act tác động gì đến việc mua và thuê xe điện?",
    ]

    print("\n" + "="*55)
    print("  DEMO: GraphRAG Querying")
    print("="*55)

    for q in demo_questions:
        result = querier.query(q, verbose=True)
        print("="*55)

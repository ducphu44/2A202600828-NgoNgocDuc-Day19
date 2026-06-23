"""
=============================================================
LAB DAY 19 — BƯỚC 2: Xây dựng Knowledge Graph (Construction)
=============================================================
Đọc knowledge_graph.json → xây dựng đồ thị với NetworkX
→ xuất ảnh visualize → lưu graph để dùng ở bước sau.

Chạy: python step2_graph_build.py
Output: graph.pkl, knowledge_graph.png, graph_stats.json
"""

import json
import pickle
import networkx as nx
import matplotlib
matplotlib.use("Agg")           # Dùng Agg backend (không cần GUI)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter
from pathlib import Path

INPUT_FILE  = "knowledge_graph.json"
GRAPH_FILE  = "graph.pkl"
IMAGE_FILE  = "knowledge_graph.png"
STATS_FILE  = "graph_stats.json"


# ============================================================
# XÂY DỰNG ĐỒ THỊ
# ============================================================
def build_graph(knowledge_file: str = INPUT_FILE) -> nx.DiGraph:
    """
    Đọc danh sách triples → xây NetworkX DiGraph (đồ thị có hướng).

    Giải thích DiGraph:
    - Mỗi Node = một thực thể (entity)
    - Mỗi Edge = một quan hệ (relation), có hướng: Subject → Object
    - Có thể có nhiều edges giữa 2 nodes (multi-edge không được dùng ở đây)
    """
    with open(knowledge_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    G = nx.DiGraph()

    # ========================
    # BƯỚC 1: Thêm Nodes
    # ========================
    # Deduplication: chuẩn hóa tên trước khi thêm
    entity_canonical: dict[str, str] = {}  # raw_name → canonical_name

    for entity in data["entities"]:
        raw = entity.strip()
        # Canonical: viết thường toàn bộ rồi title case
        # Ví dụ: "TESLA", "tesla", "Tesla" → "Tesla"
        canonical = raw.title()
        entity_canonical[raw] = canonical

        if canonical not in G:
            G.add_node(canonical, label=canonical, node_type="entity")

    print(f"  📌 Đã thêm {G.number_of_nodes()} nodes (sau deduplication)")

    # ========================
    # BƯỚC 2: Thêm Edges (Triples)
    # ========================
    edge_count = 0
    skipped = 0

    for triple in data["triples"]:
        subj_raw = triple.get("subject", "").strip()
        pred = triple.get("predicate", "").strip().upper()
        obj_raw = triple.get("object", "").strip()
        src = triple.get("source_doc", "unknown")

        # Bỏ qua nếu thiếu thông tin
        if not subj_raw or not pred or not obj_raw:
            skipped += 1
            continue

        # Lấy canonical name
        subj = entity_canonical.get(subj_raw, subj_raw.title())
        obj  = entity_canonical.get(obj_raw,  obj_raw.title())

        # Thêm node nếu chưa có (entity xuất hiện trong triple nhưng chưa có trong entities list)
        if subj not in G:
            G.add_node(subj, label=subj, node_type="entity")
        if obj not in G:
            G.add_node(obj, label=obj, node_type="entity")

        # Thêm edge (nếu đã có edge thì cộng thêm source, không tạo trùng)
        if G.has_edge(subj, obj):
            # Cập nhật relation nếu relation mới
            existing_rel = G[subj][obj].get("relation", "")
            if pred not in existing_rel:
                G[subj][obj]["relation"] += f" | {pred}"
        else:
            G.add_edge(subj, obj, relation=pred, source_doc=src, weight=1)
            edge_count += 1

    print(f"  🔗 Đã thêm {edge_count} edges (quan hệ) | Bỏ qua: {skipped}")

    return G


# ============================================================
# THỐNG KÊ ĐỒ THỊ
# ============================================================
def analyze_graph(G: nx.DiGraph) -> dict:
    """Tính các chỉ số quan trọng của đồ thị."""
    print("\n📊 Đang phân tích đồ thị...")

    # Top nodes theo số connections
    degree_seq = sorted(dict(G.degree()).items(), key=lambda x: x[1], reverse=True)
    top_nodes = degree_seq[:10]

    # Top relations
    relations = [d["relation"] for _, _, d in G.edges(data=True)]
    top_relations = Counter(relations).most_common(10)

    # Connected components (chuyển sang undirected để check)
    undirected = G.to_undirected()
    components = list(nx.connected_components(undirected))

    stats = {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "num_connected_components": len(components),
        "largest_component_size": len(max(components, key=len)) if components else 0,
        "graph_density": nx.density(G),
        "top_10_nodes_by_degree": [{"node": n, "degree": d} for n, d in top_nodes],
        "top_10_relations": [{"relation": r, "count": c} for r, c in top_relations],
    }

    print(f"  Nodes            : {stats['num_nodes']}")
    print(f"  Edges            : {stats['num_edges']}")
    print(f"  Connected comps  : {stats['num_connected_components']}")
    print(f"  Graph density    : {stats['graph_density']:.4f}")
    print(f"\n  🏆 Top 5 nodes (nhiều kết nối nhất):")
    for node, deg in top_nodes[:5]:
        print(f"     • {node:<30} degree={deg}")
    print(f"\n  🔗 Top 5 relations phổ biến nhất:")
    for rel, cnt in top_relations[:5]:
        print(f"     • {rel:<30} count={cnt}")

    return stats


# ============================================================
# VISUALIZE ĐỒ THỊ
# ============================================================
def visualize_graph(G: nx.DiGraph, image_file: str = IMAGE_FILE, max_nodes: int = 80):
    """
    Vẽ đồ thị tri thức và lưu thành file PNG.

    Chiến lược hiển thị:
    - Chỉ vẽ tối đa max_nodes nodes để đồ thị không quá dày
    - Lấy largest connected component (phần kết nối nhiều nhất)
    - Kích thước node tỉ lệ với số kết nối (degree)
    - Màu sắc theo loại quan hệ của node
    """
    print(f"\n🎨 Đang vẽ đồ thị (max {max_nodes} nodes)...")

    # Lấy largest connected component
    undirected = G.to_undirected()
    largest_cc = max(nx.connected_components(undirected), key=len)

    # Giới hạn số nodes
    top_nodes_by_degree = sorted(
        [n for n in largest_cc],
        key=lambda n: G.degree(n),
        reverse=True
    )[:max_nodes]

    sub_G = G.subgraph(top_nodes_by_degree).copy()

    # Layout
    pos = nx.spring_layout(sub_G, k=1.5, seed=42, iterations=50)

    # Kích thước node theo degree
    degrees = dict(sub_G.degree())
    node_sizes = [max(300, degrees[n] * 150) for n in sub_G.nodes()]

    # Màu node
    color_map = []
    for node in sub_G.nodes():
        deg = degrees[node]
        if deg >= 10:
            color_map.append("#E74C3C")   # Đỏ: hub quan trọng
        elif deg >= 5:
            color_map.append("#F39C12")   # Cam: node trung bình
        else:
            color_map.append("#3498DB")   # Xanh: node thường

    # Vẽ
    fig, ax = plt.subplots(figsize=(20, 15))
    ax.set_facecolor("#0D1117")
    fig.patch.set_facecolor("#0D1117")

    # Edges
    nx.draw_networkx_edges(
        sub_G, pos,
        edge_color="#444444",
        arrows=True,
        arrowsize=15,
        width=0.8,
        alpha=0.6,
        ax=ax
    )

    # Nodes
    nx.draw_networkx_nodes(
        sub_G, pos,
        node_color=color_map,
        node_size=node_sizes,
        alpha=0.9,
        ax=ax
    )

    # Labels (chỉ hiện label của nodes lớn)
    labels = {n: n for n in sub_G.nodes() if degrees[n] >= 3}
    nx.draw_networkx_labels(
        sub_G, pos,
        labels=labels,
        font_size=7,
        font_color="white",
        font_weight="bold",
        ax=ax
    )

    # Edge labels (chỉ hiện cho top edges)
    top_edges = [(u, v) for u, v in sub_G.edges()
                 if degrees[u] >= 5 or degrees[v] >= 5][:30]
    edge_labels = {(u, v): sub_G[u][v]["relation"]
                   for u, v in top_edges
                   if (u, v) in sub_G.edges()}
    nx.draw_networkx_edge_labels(
        sub_G, pos,
        edge_labels=edge_labels,
        font_size=5,
        font_color="#AAAAAA",
        ax=ax
    )

    # Legend
    legend_elements = [
        mpatches.Patch(color="#E74C3C", label="Hub (degree ≥ 10)"),
        mpatches.Patch(color="#F39C12", label="Medium (degree 5-9)"),
        mpatches.Patch(color="#3498DB", label="Leaf (degree < 5)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              facecolor="#1A1A2E", labelcolor="white", fontsize=9)

    ax.set_title(
        f"Knowledge Graph — LAB DAY 19\n"
        f"{sub_G.number_of_nodes()} nodes | {sub_G.number_of_edges()} edges (top {max_nodes} hiển thị)",
        color="white", fontsize=14, fontweight="bold", pad=15
    )
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(image_file, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    print(f"  ✅ Đồ thị đã lưu: {image_file}")


# ============================================================
# PIPELINE CHÍNH
# ============================================================
def run_graph_build():
    if not Path(INPUT_FILE).exists():
        print(f"❌ Không tìm thấy {INPUT_FILE}")
        print("   Hãy chạy step1_extraction.py trước!")
        return

    print(f"{'='*50}")
    print(f"  BƯỚC 2: XÂY DỰNG KNOWLEDGE GRAPH")
    print(f"{'='*50}")

    # Build graph
    print(f"\n🔨 Đang xây dựng đồ thị từ {INPUT_FILE}...")
    G = build_graph(INPUT_FILE)

    # Analyze
    stats = analyze_graph(G)

    # Visualize
    visualize_graph(G, IMAGE_FILE, max_nodes=80)

    # Lưu graph để dùng ở bước sau
    with open(GRAPH_FILE, "wb") as f:
        pickle.dump(G, f)
    print(f"\n  💾 Graph đã lưu: {GRAPH_FILE}")

    # Lưu stats
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"  📊 Stats đã lưu : {STATS_FILE}")

    print(f"\n{'='*50}")
    print(f"✅ GRAPH BUILD HOÀN TẤT!")
    print(f"{'='*50}")
    print(f"  📌 File graph : {GRAPH_FILE}")
    print(f"  🖼️  Ảnh đồ thị: {IMAGE_FILE}")

    return G


if __name__ == "__main__":
    run_graph_build()

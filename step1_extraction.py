"""
=============================================================
LAB DAY 19 — BƯỚC 1: Trích xuất Entities & Relations (Indexing)
=============================================================
Đọc 70 tài liệu trong /dataset/, dùng OpenAI GPT để trích xuất
các entities (thực thể) và relations (quan hệ), lưu thành triples.

Chạy: python step1_extraction.py
Output: knowledge_graph.json
"""

import os
import json
import time
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
import openai

# ============================================================
# CẤU HÌNH
# ============================================================
load_dotenv()  # Đọc OPENAI_API_KEY từ file .env

DATASET_DIR = "./dataset"
OUTPUT_FILE = "knowledge_graph.json"
MODEL = "gpt-4o-mini"          # Dùng mini để tiết kiệm chi phí
MAX_CHARS_PER_DOC = 2500       # Chỉ lấy 2500 ký tự đầu mỗi tài liệu
SLEEP_BETWEEN_CALLS = 0.3      # Tránh rate limit (giây)

# ============================================================
# PROMPT CHO LLM
# ============================================================
SYSTEM_PROMPT = """Bạn là hệ thống trích xuất tri thức (Knowledge Extraction System).
Nhiệm vụ: Đọc đoạn văn bản và trích xuất CÁC THỰC THỂ và QUAN HỆ quan trọng.

ĐỊNH NGHĨA:
- Entity (thực thể): Tên công ty, tên người, tên sản phẩm/dịch vụ, tên tổ chức, địa danh, năm mốc quan trọng
- Relation (quan hệ): Mối liên kết có ý nghĩa giữa 2 thực thể

CÁC LOẠI RELATION PHỔ BIẾN:
FOUNDED_BY, CEO_OF, ACQUIRED_BY, INVESTED_IN, PARTNERED_WITH,
PRODUCT_OF, LOCATED_IN, FOUNDED_IN, COMPETED_WITH, SUBSIDIARY_OF,
INCREASED_BY, DECREASED_BY, REGULATED_BY, SUPPORTED_BY, USED_BY

YÊU CẦU:
- Trả về JSON hợp lệ KHÔNG có markdown (không dùng ```json)
- Subject và Object phải là tên cụ thể (không phải câu)
- Relation phải là động từ dạng viết hoa, nối bằng gạch dưới
- Giới hạn tối đa 20 triples mỗi đoạn văn"""

USER_PROMPT_TEMPLATE = """Trích xuất entities và relations từ văn bản sau:

{text}

Trả về JSON theo đúng format này:
{{
  "entities": ["Entity1", "Entity2", "Entity3"],
  "triples": [
    {{"subject": "EntityA", "predicate": "RELATION_TYPE", "object": "EntityB"}},
    {{"subject": "EntityC", "predicate": "RELATION_TYPE", "object": "EntityD"}}
  ]
}}"""


# ============================================================
# HÀM ĐỌC DATASET
# ============================================================
def load_documents(dataset_dir: str) -> list[dict]:
    """Đọc và parse tất cả 70 tài liệu từ thư mục dataset."""
    docs = []
    dataset_path = Path(dataset_dir)
    txt_files = sorted(dataset_path.glob("doc_*.txt"),
                       key=lambda p: int(p.stem.split("_")[1]))

    print(f"📂 Tìm thấy {len(txt_files)} tài liệu trong {dataset_dir}/")

    for txt_file in txt_files:
        with open(txt_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Parse các trường
        doc = {
            "id": txt_file.stem,
            "query": "",
            "title": "",
            "link": "",
            "snippet": "",
            "full_content": "",
        }

        lines = content.strip().split("\n")
        in_full_content = False
        full_content_lines = []

        for line in lines:
            if line.startswith("Query:"):
                doc["query"] = line[6:].strip()
            elif line.startswith("Title:"):
                doc["title"] = line[6:].strip()
            elif line.startswith("Link:"):
                doc["link"] = line[5:].strip()
            elif line.startswith("Snippet:"):
                doc["snippet"] = line[8:].strip()
            elif line.startswith("Full Content:"):
                in_full_content = True
            elif in_full_content:
                full_content_lines.append(line)

        doc["full_content"] = "\n".join(full_content_lines).strip()
        docs.append(doc)

    print(f"✅ Đã load {len(docs)} tài liệu")
    return docs


# ============================================================
# HÀM TRÍCH XUẤT BẰNG LLM
# ============================================================
def extract_triples(client: openai.OpenAI, text: str, doc_id: str) -> dict:
    """
    Gửi một đoạn văn bản đến GPT và nhận về entities + triples.
    
    Giải thích:
    - Dùng response_format=json_object để đảm bảo output là JSON hợp lệ
    - temperature=0 để kết quả ổn định, không ngẫu nhiên
    """
    text_chunk = text[:MAX_CHARS_PER_DOC]  # Cắt bớt để tiết kiệm token

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text_chunk)},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        result = json.loads(raw)

        # Thêm doc_id vào mỗi triple để biết nguồn gốc
        for triple in result.get("triples", []):
            triple["source_doc"] = doc_id

        return result

    except json.JSONDecodeError as e:
        print(f"  ⚠️  JSON parse error ở {doc_id}: {e}")
        return {"entities": [], "triples": [], "doc_id": doc_id}
    except Exception as e:
        print(f"  ❌ Lỗi API ở {doc_id}: {e}")
        return {"entities": [], "triples": [], "doc_id": doc_id}


# ============================================================
# PIPELINE CHÍNH
# ============================================================
def run_indexing():
    """
    Pipeline Indexing hoàn chỉnh:
    1. Load 70 tài liệu
    2. Gọi LLM cho từng tài liệu → nhận entities & triples
    3. Gộp tất cả → deduplicate entities
    4. Lưu vào knowledge_graph.json
    """
    # Khởi tạo OpenAI client
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("❌ Không tìm thấy OPENAI_API_KEY! Hãy điền vào file .env")

    client = openai.OpenAI(api_key=api_key)
    print(f"✅ OpenAI client khởi tạo thành công (model: {MODEL})")

    # Load tài liệu
    docs = load_documents(DATASET_DIR)

    # Tracking
    all_entities: set[str] = set()
    all_triples: list[dict] = []
    total_tokens = 0

    print(f"\n🔄 Bắt đầu trích xuất từ {len(docs)} tài liệu...")
    print(f"   Model: {MODEL} | Max chars/doc: {MAX_CHARS_PER_DOC}\n")

    for doc in tqdm(docs, desc="Extracting", unit="doc"):
        if not doc["full_content"]:
            continue

        result = extract_triples(client, doc["full_content"], doc["id"])

        # Gom entities (chuẩn hóa: strip + title case)
        for entity in result.get("entities", []):
            normalized = entity.strip()
            if normalized:
                all_entities.add(normalized)

        # Gom triples
        for triple in result.get("triples", []):
            # Validate triple có đủ 3 trường
            if triple.get("subject") and triple.get("predicate") and triple.get("object"):
                all_triples.append(triple)

        time.sleep(SLEEP_BETWEEN_CALLS)

    # ========================
    # DEDUPLICATION
    # ========================
    # Loại bỏ triples trùng lặp hoàn toàn
    seen = set()
    unique_triples = []
    for t in all_triples:
        key = (t["subject"].lower(), t["predicate"].lower(), t["object"].lower())
        if key not in seen:
            seen.add(key)
            unique_triples.append(t)

    duplicates_removed = len(all_triples) - len(unique_triples)

    # ========================
    # LƯU KẾT QUẢ
    # ========================
    knowledge_data = {
        "metadata": {
            "total_docs_processed": len(docs),
            "total_entities": len(all_entities),
            "total_triples": len(unique_triples),
            "duplicates_removed": duplicates_removed,
            "model_used": MODEL,
        },
        "entities": sorted(list(all_entities)),
        "triples": unique_triples,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(knowledge_data, f, indent=2, ensure_ascii=False)

    # Báo cáo kết quả
    print(f"\n{'='*50}")
    print(f"✅ INDEXING HOÀN TẤT!")
    print(f"{'='*50}")
    print(f"  📄 Tài liệu xử lý : {len(docs)}")
    print(f"  🏷️  Entities tìm được : {len(all_entities)}")
    print(f"  🔗 Triples (quan hệ): {len(unique_triples)}")
    print(f"  🗑️  Trùng lặp đã xóa: {duplicates_removed}")
    print(f"  💾 Kết quả lưu tại : {OUTPUT_FILE}")
    print(f"{'='*50}")

    # Preview 5 triples đầu
    print("\n📋 Preview 5 triples đầu tiên:")
    for i, t in enumerate(unique_triples[:5]):
        print(f"  [{i+1}] ({t['subject']}) --[{t['predicate']}]--> ({t['object']}) | src: {t.get('source_doc','?')}")

    return knowledge_data


if __name__ == "__main__":
    run_indexing()

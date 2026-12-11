import bm25s
from typing import List
from src.models import AllChunksData, MinimalSource


def is_valid_query(query: str) -> bool:
    if isinstance(query, str) and bool(query.strip()):
        return True
    return False


def run_retriever(query: str, k: int) -> List[MinimalSource]:
    if k <= 0:
        print("ソースの数が有効な数じゃないです！")
        return []
    if not is_valid_query(query):
        print("Queryが有効な文字じゃないです！")
        return []

    with open("data/processed/chunk_index", "r", encoding="utf-8") as f:
        corpus_data = AllChunksData.model_validate_json(f.read())

    if len(corpus_data.chunks) < k:
        print("ソースの数がチャンク数より多すぎます！")
        return []

    retriever = bm25s.BM25.load("data/processed/bm25_index")
    query_tokens = bm25s.tokenize([query])

    results, scores = retriever.retrieve(query_tokens, k=k)
    chunk_ids = results[0]  # 1クエリ分の結果
    print(results)
    print(scores)

    return [corpus_data.chunks[cid].to_minimalsource() for cid in chunk_ids]

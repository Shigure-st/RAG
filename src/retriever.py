import bm25s
import json
from typing import List
from src.models import AllChunksData, MinimalSource


def run_retriever(query: str, k: int) -> List[MinimalSource]:
    retriever = bm25s.BM25.load("data/processed/bm25_index")
    query_tokens = bm25s.tokenize([query])

    results, scores = retriever.retrieve(query_tokens, k=k)
    chunk_ids = results[0]  # 1クエリ分の結果
    print(results)
    print(scores)

    with open("data/processed/chunk_index", "r", encoding="utf-8") as f:
        # corpus_data = json.load(f)
        corpus_data = AllChunksData.model_validate_json(f.read())

    print(corpus_data.chunks[0].file_path)
    # # print(chunk_ids)
    for cid in chunk_ids:
        print(
            f"file_path: {corpus_data.chunks[cid].file_path}"
            f"[{corpus_data.chunks[cid].first_character_index}"
            f":{corpus_data.chunks[cid].last_character_index}]"
        )
    return [corpus_data.chunks[cid] for cid in chunk_ids]
    #     # print(f"TEXT: {corpus_data[cid]['text']}")
    #     print()
    #
    #

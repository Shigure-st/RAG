import bm25s
from typing import List
from src.models import AllChunksData, MinimalSource
import time


class Retriever:
    def __init__(self):
        self.retriever = bm25s.BM25.load("data/processed/bm25_index")
        with open("data/processed/chunk_index", "r", encoding="utf-8") as f:
            self.corpus_data = AllChunksData.model_validate_json(f.read())


    @staticmethod
    def is_valid_query(query: str) -> bool:
        if isinstance(query, str) and bool(query.strip()):
            return True
        return False


    def run_retriever(self, query: str, k: int) -> List[MinimalSource]:
        if k <= 0:
            print("ソースの数が有効な数じゃないです！")
            return []
        if not self.is_valid_query(query):
            print("Queryが有効な文字じゃないです！")
            return []
        if len(self.corpus_data.chunks) < k:
            print("ソースの数がチャンク数より多すぎます！")
            return []

        query_tokens = bm25s.tokenize([query])

        results, scores = self.retriever.retrieve(query_tokens, k=k)
        chunk_ids = results[0]  # 1クエリ分の結果
        # print(results)
        # print(scores)

        return [self.corpus_data.chunks[cid].to_minimalsource() for cid in chunk_ids]

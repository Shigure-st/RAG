from pathlib import Path
from typing import Collection
from rank_bm25 import BM25Okapi
from src.loading import get_file_path
from chonkie import RecursiveChunker, CodeChunker
import bm25s
import numpy as np
from fastembed import TextEmbedding
from tqdm import tqdm
import json
from src.models import MinimalSource, IndexedChunk, AllChunksData
from typing import List


def chunk_file(
        file_path: Path,
        chunker: CodeChunker | RecursiveChunker,
        max_chunk_size: int,
        chunk_id,
) -> List[IndexedChunk]:
    chunks_list = []
    with open(file_path, encoding="utf-8") as f:
        text = f.read()
    chunks = chunker(text)
    current_start = None
    current_end = None
    for chunk in chunks:
        if current_start is None:
            current_start = chunk.start_index
            current_end = chunk.end_index
            continue

        potential_size = chunk.end_index - current_start
        if potential_size <= max_chunk_size / 2:
            current_end = chunk.end_index
        else:
            if current_end - current_start > max_chunk_size:
                current_end = current_start + max_chunk_size
            merged_text = text[current_start:current_end]
            chunk_data = IndexedChunk(
                file_path=str(file_path),
                first_character_index=current_start,
                last_character_index=current_end,
                chunk_id=chunk_id,
                text=merged_text
            )
            chunks_list.append(chunk_data)
            chunk_id += 1

            current_start = chunk.start_index
            current_end = chunk.end_index
            # pbar.set_postfix(chunks=len(all_chunks))


    if current_start is not None:
        if current_end - current_start > max_chunk_size:
            current_end = current_start + max_chunk_size
        merged_text = text[current_start:current_end]
        chunk_data = IndexedChunk(
            file_path=str(file_path),
            first_character_index=current_start,
            last_character_index=current_end,
            chunk_id=chunk_id,
            text=merged_text
        )
        chunks_list.append(chunk_data)
        chunk_id += 1
        # pbar.set_postfix(chunks=len(all_chunks))

    return chunks_list


def run_indexing(max_chunk_size: int = 2000):
    text_chunker = RecursiveChunker(
        tokenizer="character",
        chunk_size=max_chunk_size
    )

    code_chunker = CodeChunker(
        language="python",      # Specify the programming language
        tokenizer="character",  # Default tokenizer (or use "gpt2", etc.)
        chunk_size=max_chunk_size,        # Maximum tokens per chunk
        include_nodes=False     # Optionally include AST nodes in output
    )

    embedding_model = TextEmbedding(
        model_name="minishlab/potion-base-8M",
        threads=6
    )

    dir_path = Path("data/raw/vllm-0.10.1")
    extension = {".py", ".md"}
    all_chunks = []
    chunk_id = len(all_chunks)

    file_list = list(get_file_path(dir_path, extension))
    with tqdm(file_list, desc="Chunking", unit="file") as pbar:
        for file_path in pbar:
            if file_path.suffix == ".py":
                chunker = code_chunker
            else:
                chunker = text_chunker
            chunk_list = chunk_file(file_path, chunker, max_chunk_size, chunk_id)
            all_chunks.extend(chunk_list)
            chunk_id = len(all_chunks)
            pbar.set_postfix(chunks=len(all_chunks))
    all_chunk_text = [x.text for x in all_chunks]


    embeddings_generator = embedding_model.embed(all_chunk_text)
    vector_text = np.array(list(tqdm(
                    embeddings_generator,
                    total=len(all_chunks),
                    desc="ベクトル変換中")))
    model_path = Path("data/processed/potion-8m_index.npy")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(model_path, vector_text)

    corpus_tokens = bm25s.tokenize(all_chunk_text)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    bm25_path = Path("data/processed/bm25_index")
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    retriever.save(bm25_path)


    collections = AllChunksData(chunks=all_chunks)
    json_str = collections.model_dump_json(indent=2)
    chunk_path = Path("data/processed/chunk_index")
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    with open(chunk_path, "w", encoding="utf-8") as f:
        f.write(json_str)
        # json.dump(all_chunks, f, ensure_ascii=False, indent=2)


# with open("data/processed/chunk_index", "r", encoding="utf-8") as f:
#     corpus_data = json.load(f)
# corpus_texts = [data["text"] for data in corpus_data]
# corpus_tokens = bm25s.tokenize(corpus_texts)
#
# retriever = bm25s.BM25()
# retriever.index(corpus_tokens)
# retriever.save("data/processed/bm25_index")

# with open("data/processed/chunks.json", encoding="utf-8") as f:
#     chunks = json.load(f)  # chunk_id == リストのインデックス、という前提
#
# query_tokens = bm25s.tokenize("Hello World")
# results, scores = retriever.retrieve(query_tokens, k=10)
# chunk_ids = results[0]  # 1クエリ分の結果
# print(results)
# print(scores)
# print(chunk_ids)
# for cid in chunk_ids:
#     print(f"file_path: {corpus_data[cid]['file_path']}")
#     print(f"first_character_index: {corpus_data[cid]['first_character_index']}")
#     print(f"last_character_index: {corpus_data[cid]['last_character_index']}")
#     print(f"TEXT: {corpus_data[cid]['text']}")
#     print()
#     print()
#     print()



# bm25の動作テストであり本番実装ではない
# 事前に単語分割(トークン化)したリストのリストを渡す
# chunk_texts = [
#         "The quick brown fox jumps over the lazy dog.",
#         "FOX! FOX! FOX! The Fox is very fast.",
#         "Artificial Intelligence and Machine Learning! are changing the world.",
#         "Hello world"
# ]
# # chunk_split = [text.lower().split() for text in chunk_texts]  # 英語なら空白区切りでOK
#
# tokenizer_pattern = re.compile(r"[a-z0-9_]+")
# def tokenize(text: str) -> list[str]:
#     return tokenizer_pattern.findall(text.lower())
# tokenized_corpus = [tokenize(text) for text in chunk_texts]
# bm25 = BM25Okapi(tokenized_corpus)
#
# query = "machine learning"
# tokenized_query = query.lower().split()
# scores = bm25.get_scores(tokenized_query)  # 各チャンクとのスコア(numpy配列)
#
# top_k_indices = scores.argsort()[::-1][:10]  # 上位10件のインデックス
# print(top_k_indices)

import fire
from src.indexing import run_indexing
from src.retriever import Retriever


class RAGCLI:
    """RAG System Command Line Interface"""

    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Ingest data/raw/ and build the index under data/processed/.
        """

        run_indexing(max_chunk_size=int(max_chunk_size))


    def search(self, query: str, k: int = 5) -> None:
        """
        Return the top-k sources for a single query.
        """

        print("[CLI TEST] search コマンドが呼ばれました。")
        print(f"[CLI TEST] query = {query} k = {k}")
        retriever = Retriever()
        retriever_list = retriever.run_retriever(query, k=int(k))
        print("==========================================")
        for ret in retriever_list:
            print(
                f"file_path: {ret.file_path}"
                f"[{ret.first_character_index}"
                f":{ret.last_character_index}]"
            )


def main() -> None:
    fire.Fire(RAGCLI)


if __name__ == "__main__":
    main()

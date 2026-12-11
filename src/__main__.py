from tqdm import tqdm
import fire
from src.models import RagDataset, MinimalSearchResults, StudentSearchResults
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

    def search_dataset(self, dataset_path: str, k: int, save_directory: str):
        print("[CLI TEST] search_dataset コマンドが呼ばれました。")
        print(f"[CLI TEST] data_path = {dataset_path} k = {k} save_path = {save_directory}")
        with open(dataset_path, "r", encoding="utf-8") as f:
            rag_dataset = RagDataset.model_validate_json(f.read())
        retriever = Retriever()
        search_results = []
        with tqdm(rag_dataset.rag_questions, desc="Seaching", unit="Question") as pbar:
            for rag_q in pbar:
                retriever_list = retriever.run_retriever(rag_q.question, k=int(k))
                search_result = MinimalSearchResults(
                    question_id=rag_q.question_id,
                    question=rag_q.question,
                    retrieved_sources=retriever_list
                )
                search_results.append(search_result)

        student_results = StudentSearchResults(
            search_results=search_results,
            k=int(k)
        )
        print(student_results.search_results[0])



def main() -> None:
    fire.Fire(RAGCLI)


if __name__ == "__main__":
    main()

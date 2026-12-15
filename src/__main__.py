from tqdm import tqdm
import fire
from src.models import AnsweredQuestion, RagDataset, MinimalSearchResults, StudentSearchResults, UnansweredQuestion, AnsweredQuestion
from src.indexing import run_indexing
from src.retriever import Retriever
from src.evaluate import calculate_recall_at_k
from pathlib import Path
import json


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
        dataset_p = Path(dataset_path)
        with dataset_p.open("r", encoding="utf-8") as f:
            rag_dataset = RagDataset.model_validate_json(f.read())
        retriever = Retriever()
        search_results = []
        with tqdm(rag_dataset.rag_questions, desc="Searching", unit="Question") as pbar:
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
        json_str = student_results.model_dump_json(indent=2)
        save_path = Path(save_directory) / dataset_p.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", encoding="utf-8") as f:
            f.write(json_str)
        print(f"Saved student_search_results to {save_path}")


    def evaluate(self, student_search_results_path: str, dataset_path: str):
        print("[CLIテスト]evaluateコマンドが呼ばれました。 ")
        print(f"student_search_results:{student_search_results_path}")
        print(f"dataset_path:{dataset_path}")

        student_path = Path(student_search_results_path)
        answer_path = Path(dataset_path)

        with student_path.open("r", encoding="utf-8") as f:
            student_data = StudentSearchResults.model_validate_json(f.read())
        results = student_data.search_results

        with answer_path.open("r", encoding="utf-8") as f:
            answer_data = RagDataset.model_validate_json(f.read())
        answers = [q for q in answer_data.rag_questions if isinstance(q, AnsweredQuestion)]

        if not answers:
            print("答えのファイルがおかしいよ")
            return
        results_dict = {r.question_id: r for r in results}
        total_score = 0

        for answer in answers:
            result = results_dict.get(answer.question_id)
            if result is None:
                continue
            sources = answer.sources
            total_score += calculate_recall_at_k(sources, result, 10)
        recall = total_score / len(answers)
        print(f"recall:{recall}")



def main() -> None:
    fire.Fire(RAGCLI)


if __name__ == "__main__":
    main()

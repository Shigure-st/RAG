"""Python fireを使用するためのエントリーポイント."""
from tqdm import tqdm
import fire
from src.models import (
    AnsweredQuestion,
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults
)
from src.indexing import run_indexing
from src.retriever import Retriever
from src.evaluate import calculate_recall_at_k
from src.generator import AnswerGenerator
from pathlib import Path


class RAGCLI:
    """RAGシステムを使うためのコマンドラインインターフェース."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """data/raw/ 以下のファイルをチャンク化してdata/processed/にインデックスとして保存する.

        Args:
            max_chunk_size: チャンク分割するサイズ(文字数).
        """
        run_indexing(max_chunk_size=int(max_chunk_size))

    def search(self, query: str, k: int = 5) -> None:
        """単一クエリの検索結果を返す.

        Args:
            query: 検索するキーワード.
            k: 検索結果の上位k件のソース.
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

    def search_dataset(
            self,
            dataset_path: str,
            k: int,
            save_directory: str
    ) -> None:
        """データセットをバッチ処理する.

        Args:
            dataset_path: 検索する質問データセットの格納されたパス.
            k : 検索結果の上位k件のソース.
            save_directory: 全ての質問の検索結果の保存先パス.
        """
        print("[CLI TEST] search_dataset コマンドが呼ばれました。")
        print(f"[CLI TEST] data_path = {dataset_path} k = {k} save_path = {save_directory}")

        search_results = []
        dataset_p = Path(dataset_path)
        with dataset_p.open("r", encoding="utf-8") as f:
            rag_dataset = RagDataset.model_validate_json(f.read())

        retriever = Retriever()

        with tqdm(
            rag_dataset.rag_questions,
            desc="Searching",
            unit="Question"
        ) as pbar:
            for rag_q in pbar:

                retriever_list = retriever.run_retriever(
                    rag_q.question,
                    k=int(k)
                )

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

    def evaluate(
            self,
            student_search_results_path: str,
            dataset_path: str
    ) -> None:
        """Recall@kを計算するための自分用評価関数.

        Args:
            student_search_results_path: 検索結果の格納されたパス.
            dataset_path: 答え合わせ用のデータが格納されたパス.
        """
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
        answers = [
            q
            for q in answer_data.rag_questions
            if isinstance(q, AnsweredQuestion)
        ]

        if not answers:
            print("答えのファイルがおかしいよ")
            return
        results_dict = {r.question_id: r for r in results}

        print()
        print("🎯 Evaluation Results")
        print("========================================")
        print(f"📊 Questions evaluated: {len(results)}")
        recall_count = [1, 3, 5, 10]
        for k in recall_count:
            total_score = 0.0
            for answer in answers:
                result = results_dict.get(answer.question_id)
                if result is None:
                    continue
                sources = answer.sources
                total_score += calculate_recall_at_k(sources, result, k)
            recall = total_score / len(answers)
            print(f"📈 Recall@{k}: {recall:.3f} ({recall * 100:.1f}%)")


    def answer(self, query: str, k: int = 5) -> None:
        """単一クエリの検索結果を返す.

        Args:
            query: 検索するキーワード.
            k: 検索結果の上位k件のソース.
        """
        print("[CLI TEST] answer コマンドが呼ばれました。")
        print(f"[CLI TEST] query = {query} k = {k}")
        retriever = Retriever()
        answer_generater = AnswerGenerator()
        retriever_list = retriever.run_retriever(query, k=int(k))
        print("==========================================")
        # source_text = []
        # for i, ret in enumerate(retriever_list, start=1):
        #     text = answer_generater.extract_text(ret)
        #     if text == "":
        #         continue
        #     format_text = (
        #         f"[SOURCE {i}]\n"
        #         f"File: {ret.file_path}\n"
        #         f"Content:\n{text}"
        #     )
        #     source_text.append(format_text)
        # context = "\n\n----\n\n".join(source_text)
        # prompt = f"<context>\n{context}\n</context>\n\n<question>\n{query}\n</question>"
        answer = answer_generater.generate_answer(query, retriever_list)
        print(answer)


def main() -> None:
    """RAG CLIをPython fire経由で実行する."""
    fire.Fire(RAGCLI)


if __name__ == "__main__":
    main()

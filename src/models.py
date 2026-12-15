"""パイプライン処理するデータをPydanticで管理するデータモデル."""
from typing import Self, List
import uuid

from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """インデックス化したデータから検索した結果を格納するデータクラス.

    Attributes:
        file_path: 検索したデータのファイルパス.
        first_character_index: 検索したデータのファイルの始まりのインデックス.
        last_character_index: 検索したデータのファイルの終わりのインデックス.
    """

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    @model_validator(mode='after')
    def check_character_index(self) -> Self:
        """末尾文字のインデックスが先頭文字よりも後かを確認する."""
        if self.last_character_index <= self.first_character_index:
            raise ValueError(
                f"last_character_index ({self.last_character_index}) は"
                f"first_character_index({self.first_character_index})より"
                "大きい必要があります。"
            )
        return self


class IndexedChunk(MinimalSource):
    """チャンク化したデータ情報を格納するデータクラス.

    Attributes:
        chunk_id: 分割したチャンクのインデックス.
        text: チャンク分割したテキスト本文.
    """

    chunk_id: int = Field(ge=0)
    text: str

    def to_minimalsource(self) -> MinimalSource:
        """親クラスのインスタンスを返すメソッド.

        textといった属性を除いた親クラスのMinimalSourceインスタンスを
        作成するメソッド.

        Returns:
            MinimalSourceのインスタンス
        """
        return MinimalSource(
            file_path=self.file_path,
            first_character_index=self.first_character_index,
            last_character_index=self.last_character_index
        )


class AllChunksData(BaseModel):
    """IndexedChunkをリストでラッパーするデータクラス.

    Attributes:
        chunks: チャンク情報.
    """

    chunks: List[IndexedChunk]


class UnansweredQuestion(BaseModel):
    """未回答の質問を格納するデータクラス.

    Attributes:
        question_id: 質問の固有ID.
        question: 質問内容.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """質問の回答とソースを格納するデータクラス.

    Attributes:
        sources: 回答のソース.
        answer: 回答内容.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """回答済みと未回答のデータクラスを格納するデータクラス.

    Attributes:
        rag_questions: 回答済みと未回答のデータクラス両方をリストで管理.
    """

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """質問と検索結果を格納するデータクラス.

    Attributes:
        question_id: 質問の固有ID.
        question: 質問内容.
        retrieved_sources: 検索結果のリスト.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """質問と検索結果と回答を格納するデータクラス.

    Attributes:
        answer: 回答内容.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """検索結果を格納するデータクラス.

    Attributes:
        search_results: 質問と検索結果を格納するデータクラスのリスト.
        k: リクエストされた結果の数.
    """

    search_results: List[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(BaseModel):
    """検索結果と回答を格納するデータクラス.

    Attributes:
        search_results: 質問と検索結果と回答を格納するデータクラスのリスト.
        k: リクエストされた結果の数.
    """

    search_results: List[MinimalAnswer]
    k: int = Field(ge=0)

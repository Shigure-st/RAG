"""パイプライン処理するデータをPydanticで管理するデータモデル."""
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self


class MinimalSource(BaseModel):
    """インデックス化したデータから検索した結果を格納するデータクラス.

    Attributes:
        file_path:検索したデータのファイルパス.
        first_character_index:検索したデータのファイルの始まりのインデックス.
        last_character_index:検索したデータのファイルの終わりのインデックス.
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
        chunk_id:分割したチャンクのインデックス.
        text:チャンク分割したテキスト本文.
    """

    chunk_id: int = Field(ge=0)
    text: str

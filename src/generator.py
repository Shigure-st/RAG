from typing import List
from src.models import MinimalSource
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def _extract_text(source: MinimalSource) -> str:
    try:
        with open(source.file_path, mode='r', encoding='utf-8') as f:
            text = f.read()
            return text[source.first_character_index:source.last_character_index]
    except FileNotFoundError:
        print(f"FilePath:{source.file_path} is not unavailable")
        return ""

class AnswerGenerator:
    def __init__(self):
        self.model_name = "Qwen/Qwen3-0.6B"

        # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
        )


    def build_prompt(self, query: str, retriever_list: List[MinimalSource]):
        source_text = []
        total_token = 0
        max_context_tokens = 2000
        for i, ret in enumerate(retriever_list, start=1):
            text = _extract_text(ret)
            if text == "":
                continue
            format_text = (
                f"[SOURCE {i}]\n"
                f"File: {ret.file_path}\n"
                f"Content:\n{text}"
            )
            total_token += len(self.tokenizer.encode(format_text, add_special_tokens=False))
            if total_token > max_context_tokens and source_text:
                break
            source_text.append(format_text)
        context = "\n\n----\n\n".join(source_text)
        prompt = f"<context>\n{context}\n</context>\n\n<question>\n{query}\n</question>"

        return prompt


    def generate_answer(self, query: str, retriever_list: List[MinimalSource]):
        # model_name = "Qwen/Qwen3-0.6B"
        #
        # # load the tokenizer and the model
        # tokenizer = AutoTokenizer.from_pretrained(model_name)
        # model = AutoModelForCausalLM.from_pretrained(
        #     model_name,
        #     torch_dtype="auto",
        # )

        # prepare the model input
        # prompt = "Give me a short introduction to large language model."
        prompt = self.build_prompt(query, retriever_list)
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using ONLY the provided context.\n"
                    "If the context does not contain the answer, say \"I cannot find the answer in the provided context.\"\n"
                    "Be concise and do not add outside knowledge."
                )
            },
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        # conduct text completion
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                # max_new_tokens=32768
                max_new_tokens=512,
                do_sample=False,
            )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        print("thinking content:", thinking_content)
        # print("content:", content)
        return content


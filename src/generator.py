from src.models import MinimalSource
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_text(source: MinimalSource):
    try:
        with open(source.file_path, mode='r', encoding='utf-8') as f:
            text = f.read()
            return text[source.first_character_index:source.last_character_index]
    except FileNotFoundError:
        print("file is not found")

def generate_answer(prompt: str):
    model_name = "Qwen/Qwen3-0.6B"

    # load the tokenizer and the model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
    )

    # prepare the model input
    # prompt = "Give me a short introduction to large language model."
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
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        # max_new_tokens=32768
        max_new_tokens=512
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    # parsing thinking content
    try:
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    print("thinking content:", thinking_content)
    print("content:", content)


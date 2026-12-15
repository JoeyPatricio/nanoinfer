def main() -> None:
    from huggingface_hub.utils import disable_progress_bars
    from transformers import AutoTokenizer

    from tinyserve.engine import generate
    from tinyserve.model import Qwen2
    from tinyserve.weights import MODEL

    disable_progress_bars()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen2()

    while True:
        prompt = input(">>> ")
        if prompt == "exit":
            break

        enc = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        out = generate(
            model,
            enc["input_ids"].cuda(),
            max_new_tokens=256,
            eos_token_id=tok.eos_token_id,
        )
        print(tok.decode(out[0], skip_special_tokens=True))

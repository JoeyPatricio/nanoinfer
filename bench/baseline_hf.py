# bench/baseline_hf.py
import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
prompts = json.load(open("tests/prompts.json"))

def encode(p):
    enc = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    return enc["input_ids"].cuda()

@torch.inference_mode()
def bench(p, n=256):
    ids = encode(p)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
    torch.cuda.synchronize()
    return n / (time.perf_counter() - t0)

bench(prompts[0])  # warmup
rates = [bench(p) for p in prompts]
print(f"HF generate, batch 1: {sum(rates)/len(rates):.1f} tok/s")

# Golden outputs for the correctness test
golden = {}
with torch.inference_mode():
    for i, p in enumerate(prompts):
        ids = encode(p)
        out = model.generate(ids, max_new_tokens=64, do_sample=False)
        golden[i] = out[0, ids.shape[1]:].tolist()
json.dump(golden, open("tests/golden.json", "w"))

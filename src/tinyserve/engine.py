import torch


def greedy_step(logits):
    # TODO: Pick the highest-scoring token at the last position.
    # Input: (1, T, vocab_size). Return token IDs shaped (1, 1).
    raise NotImplementedError("Implement greedy_step")


@torch.inference_mode()
def generate(model, ids, max_new_tokens, eos_token_id):
    # TODO: Remember the prompt length for this single sequence.
    # TODO: Run model.forward on the growing sequence and use greedy_step
    # to append one token at a time, up to max_new_tokens.
    # TODO: Stop after appending EOS. Return only new IDs shaped (1, N).
    raise NotImplementedError("Implement generate")

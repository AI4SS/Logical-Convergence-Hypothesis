"""Last-prompt-token features and first-answer-token scores for causal LMs."""

import torch

from .probes import world_prompts


def answer_ids(tokenizer, answers):
    """Map space-prefixed answers to distinct single tokens in semantic order."""
    tokens = [tokenizer.encode(answer, add_special_tokens=False) for answer in answers]
    if not tokens or any(len(ids) != 1 for ids in tokens):
        raise ValueError("Each answer must be a single token, including any leading space.")
    ids = [item[0] for item in tokens]
    if len(set(ids)) != len(ids) or tokenizer.unk_token_id in ids:
        raise ValueError("Use distinct, known answer tokens.")
    return ids


@torch.inference_mode()
def last_token(model, tokenizer, prompts, *, layers=None, answers=None, batch_size=8):
    """Return (N, L, D) hidden states and optional (N, C) answer logits as arrays.

    Indices are zero-based decoder blocks. We use the model's hidden_states[1:],
    excluding the embeddings. The final entry can include final normalization.
    """
    prompts = list(prompts)
    if model.training or tokenizer.padding_side != "left" or tokenizer.pad_token_id is None:
        raise ValueError("Use model.eval() and a left-padding tokenizer with a pad token.")
    if not prompts or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Provide at least one prompt and a positive batch size.")
    depth = model.config.num_hidden_layers
    layers = tuple(range(depth) if layers is None else layers)
    if not layers or any(not isinstance(i, int) or not 0 <= i < depth for i in layers):
        raise ValueError(f"Select at least one block in 0..{depth - 1}.")
    ids = answer_ids(tokenizer, answers) if answers is not None else None
    device = model.get_input_embeddings().weight.device
    features, logits = [], []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(
            prompts[start:start + batch_size], padding=True, return_tensors="pt",
            return_token_type_ids=False, truncation=False,
        ).to(device)
        if not batch.attention_mask[:, -1].all():
            raise ValueError("Each row must end with a real prompt token.")
        out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden = [out.hidden_states[i + 1][:, -1].float().cpu() for i in layers]
        features.append(torch.stack(hidden, dim=1))
        if ids is not None:
            logits.append(out.logits[:, -1, ids].float().cpu())
        del out
    return torch.cat(features).numpy(), torch.cat(logits).numpy() if logits else None


def extract_worlds(model, tokenizer, scenarios, *, layers=None, batch_size=8):
    """Return (N, L, 3, 6, D) states with scenarios in input order."""
    prompts = [
        prompt for case in scenarios
        for prompt in world_prompts(case["worlds"], case["claims"])
    ]
    x, _ = last_token(model, tokenizer, prompts, layers=layers, batch_size=batch_size)
    return x.reshape(-1, 3, 6, x.shape[1], x.shape[2]).transpose(0, 3, 1, 2, 4)

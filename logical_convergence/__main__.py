"""Inspect a layer of saved states or measure a local causal language model."""

import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import TRUTH, hexagon_cka, pca2, profiles, remove_axis, truth_axis


def _example():
    """Illustrate Proposition 1 using synthetic offsets and one shared axis."""
    rng = np.random.default_rng(42)
    return rng.normal(size=(6, 8)) + TRUTH[..., None] * rng.normal(size=8)


def _from_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .extraction import extract_worlds

    cases = json.loads(args.scenarios.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype="auto",
    ).to(args.device).eval()
    block = args.block if args.block is not None else model.config.num_hidden_layers - 1
    print(f"Decoder block {block} (zero-based)")
    return extract_worlds(model, tokenizer, cases, layers=[block], batch_size=args.batch_size)[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--states", type=Path, help="NumPy file, (N,3,6,D) or (3,6,D)")
    source.add_argument("--model", type=Path, help="local Hugging Face causal LM directory")
    parser.add_argument("--scenarios", type=Path, help="JSON list of world and claim mappings")
    parser.add_argument("--block", type=int, help="zero-based decoder block (default: last)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if bool(args.model) != bool(args.scenarios) or (args.block is not None and not args.model):
        parser.error("Use --model and --scenarios together. --block requires --model.")
    if args.model:
        states = _from_model(args)
    elif args.states:
        states = np.load(args.states, allow_pickle=False)
    else:
        print("Synthetic truth-only example (Proposition 1)")
        states = _example()
    psi = profiles(states)
    print(f"Operator profiles: {psi.shape}")
    print(f"Hexagon CKA: {hexagon_cka(states):.6f}")
    print("PCA scores in A, I, Y, O, E, U order:")
    print(np.round(pca2(psi), 5))
    try:
        axis = truth_axis(states)
    except ValueError as error:
        print(error)
        return
    residual, share = remove_axis(states, axis)
    print(f"Truth-axis variance share: {share:.6f}")
    try:
        score = hexagon_cka(residual)
    except ValueError:
        print("Residual CKA undefined (zero centered Gram).")
    else:
        print(f"Residual CKA: {score:.6f}")


if __name__ == "__main__":
    main()

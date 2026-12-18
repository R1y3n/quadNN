#!/usr/bin/env python3
"""
Run inference for the quadratic-solver model using ONNX Runtime (no PyTorch needed).

Usage:
  python3 infer.py --model math_transformer.onnx
  python3 infer.py --model math_transformer.onnx --prompt "Solve the quadratic equation using the Discriminant (Delta) method: 2x^2 + (-3)x + (-5) = 0"
  python3 infer.py --interactive
"""
import argparse
import numpy as np
import onnxruntime as ort

# ==========================================
# 1. CHARACTER TOKENIZER & VOCABULARY
# (must match train.py exactly)
# ==========================================
SPECIAL_TOKENS = ["<PAD>", "<EOS>", "<SEP>"]
CHARS = sorted(list("0123456789+-*/=^().,: abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_\n"))
VOCAB = SPECIAL_TOKENS + CHARS

PAD_IDX = VOCAB.index("<PAD>")
EOS_IDX = VOCAB.index("<EOS>")
SEP_IDX = VOCAB.index("<SEP>")

char2idx = {c: i for i, c in enumerate(VOCAB)}
idx2char = {i: c for i, c in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)


def encode(text):
    return [char2idx[c] for c in text if c in char2idx]


def decode(tokens):
    return "".join([idx2char[t] for t in tokens if t not in (PAD_IDX, EOS_IDX, SEP_IDX)])


# ==========================================
# 2. INFERENCE
# ==========================================
def solve_equation(session: ort.InferenceSession, prompt: str, max_new_tokens: int = 300) -> str:
    input_tokens = encode(prompt) + [SEP_IDX]
    tokens = list(input_tokens)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    for _ in range(max_new_tokens):
        if len(tokens) >= 512:
            break
        x = np.array([tokens], dtype=np.int64)
        logits = session.run([output_name], {input_name: x})[0]  # (1, seq, vocab)
        next_token_logits = logits[0, -1, :]
        next_token = int(np.argmax(next_token_logits))

        if next_token == EOS_IDX:
            break
        tokens.append(next_token)

    generated = decode(tokens[len(input_tokens):])
    return generated


def main():
    parser = argparse.ArgumentParser(description="Run inference with a trained quadratic-solver ONNX model")
    parser.add_argument("--model", default="math_transformer.onnx", help="Path to model .onnx file")
    parser.add_argument("--prompt", default=None, help="Prompt to solve. If omitted, uses a default test prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="Max tokens to generate")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode: read prompts from stdin")
    args = parser.parse_args()

    print(f"Loading ONNX model: {args.model}")
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print("Model loaded.\n")

    def run_one(prompt):
        print("Prompt:", prompt)
        result = solve_equation(sess, prompt, max_new_tokens=args.max_new_tokens)
        print("Generated:\n" + result)
        print("-" * 60)
        return result

    if args.interactive:
        print("Enter a prompt (empty line to quit):")
        while True:
            try:
                prompt = input("> ").strip()
            except EOFError:
                break
            if not prompt:
                break
            run_one(prompt)
    else:
        prompt = args.prompt or "Solve the quadratic equation using the Discriminant (Delta) method: 2x^2 + (-3)x + (-5) = 0"
        run_one(prompt)


if __name__ == "__main__":
    main()

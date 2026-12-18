#!/usr/bin/env python3
"""
Run inference for the quadratic-solver model using ONNX Runtime (no PyTorch needed).

Usage:
  python3 infer.py --model math_transformer.onnx
  python3 infer.py --model math_transformer.onnx --prompt "Solve the quadratic equation using the Discriminant (Delta) method: 2x^2 - 3x - 5 = 0"
  python3 infer.py --interactive
"""
import argparse
import re
import math
import cmath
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


# ==========================================
# 3. DETERMINISTIC VERIFICATION
# ==========================================
def _parse_coeff(s):
    s = s.strip()
    # handle parentheses like (-3)
    m = re.fullmatch(r'\(([-+]?\d+(?:\.\d+)?)\)', s)
    if m:
        return float(m.group(1))
    return float(s)


def parse_quadratic_prompt(prompt: str):
    """
    Parse a,b,c from prompts like:
      ...: 2x^2 - 3x - 5 = 0
      ...: 2x^2 + (-3)x + (-5) = 0
      ...: -x^2 + 4x - 4 = 0
    Returns (a,b,c) as floats or None.
    """
    # Take part after last ':' if present
    eq = prompt.split(':')[-1].strip()
    eq = eq.replace('= 0', '').replace('=0', '').strip()

    # Normalize unicode minus
    eq = eq.replace('−', '-')

    # Pattern 1: old format like 2x^2 + (-3)x + (-5)
    m = re.fullmatch(
        r'\s*([+-]?\s*\d+(?:\.\d+)?)\s*x\^2\s*([+-])\s*\(([-+]?\d+(?:\.\d+)?)\)\s*x\s*([+-])\s*\(([-+]?\d+(?:\.\d+)?)\)\s*',
        eq
    )
    if m:
        a = float(m.group(1).replace(' ', ''))
        b = float(m.group(3))
        if m.group(2) == '-':
            b = -b
        c = float(m.group(5))
        if m.group(4) == '-':
            c = -c
        return a, b, c

    # Pattern 2: clean format like 2x^2 - 3x - 5  or -x^2 + x + 1
    # ax^2
    m = re.match(r'\s*([+-]?\s*(?:\d+(?:\.\d+)?)?)\s*x\^2', eq)
    if not m:
        return None
    a_str = m.group(1).replace(' ', '')
    if a_str in ('', '+'):
        a = 1.0
    elif a_str == '-':
        a = -1.0
    else:
        a = float(a_str)
    rest = eq[m.end():]

    # bx
    m2 = re.match(r'\s*([+-])\s*(\d+(?:\.\d+)?)?\s*x(?!\^)', rest)
    b = 0.0
    if m2:
        sign = -1.0 if m2.group(1) == '-' else 1.0
        coeff = float(m2.group(2)) if m2.group(2) is not None else 1.0
        b = sign * coeff
        rest = rest[m2.end():]

    # c
    m3 = re.match(r'\s*([+-])\s*(\d+(?:\.\d+)?)\s*$', rest)
    c = 0.0
    if m3:
        sign = -1.0 if m3.group(1) == '-' else 1.0
        c = sign * float(m3.group(2))
        rest = rest[m3.end():]

    if rest.strip() != '':
        # Couldn't parse fully
        return None
    return a, b, c


def fmt_num(x):
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    s = f"{x:.6f}".rstrip('0').rstrip('.')
    return s if s else "0"


def fmt_complex(z: complex) -> str:
    r = fmt_num(z.real)
    im = fmt_num(abs(z.imag))
    sign = "+" if z.imag >= 0 else "-"
    return f"{r} {sign} {im}i"


def deterministic_roots(a, b, c):
    """Compute roots deterministically and return a verification string."""
    delta = b*b - 4*a*c
    lines = []
    lines.append(f"[VERIFY] Deterministic check for a={fmt_num(a)}, b={fmt_num(b)}, c={fmt_num(c)}")
    lines.append(f"[VERIFY] Delta = b^2 - 4ac = {fmt_num(delta)}")
    if delta > 1e-9:
        sqrt_delta = math.sqrt(delta)
        x1 = (-b + sqrt_delta) / (2*a)
        x2 = (-b - sqrt_delta) / (2*a)
        lines.append(f"[VERIFY] Two real roots: x1 = {fmt_num(x1)}, x2 = {fmt_num(x2)}")
    elif abs(delta) <= 1e-9:
        x = -b / (2*a)
        lines.append(f"[VERIFY] One repeated real root: x = {fmt_num(x)}")
    else:
        sqrt_delta = cmath.sqrt(delta)
        x1 = (-b + sqrt_delta) / (2*a)
        x2 = (-b - sqrt_delta) / (2*a)
        # ensure complex
        if not isinstance(x1, complex):
            x1 = complex(x1)
        if not isinstance(x2, complex):
            x2 = complex(x2)
        lines.append(f"[VERIFY] Two complex roots: x1 = {fmt_complex(x1)}, x2 = {fmt_complex(x2)}")
    return "\n".join(lines)


# ==========================================
# 4. CLI
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Run inference with a trained quadratic-solver ONNX model")
    parser.add_argument("--model", default="math_transformer.onnx", help="Path to model .onnx file")
    parser.add_argument("--prompt", default=None, help="Prompt to solve. If omitted, uses a default test prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="Max tokens to generate")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode: read prompts from stdin")
    parser.add_argument("--no-verify", action="store_true", help="Skip deterministic verification")
    args = parser.parse_args()

    print(f"Loading ONNX model: {args.model}")
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print("Model loaded.\n")

    def run_one(prompt):
        print("Prompt:", prompt)
        result = solve_equation(sess, prompt, max_new_tokens=args.max_new_tokens)
        print("Generated (model):\n" + result)
        if not args.no_verify:
            parsed = parse_quadratic_prompt(prompt)
            if parsed is None:
                print("[VERIFY] Could not parse coefficients from prompt; skipping deterministic check.")
            else:
                a, b, c = parsed
                print(deterministic_roots(a, b, c))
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
        prompt = args.prompt or "Solve the quadratic equation using the Discriminant (Delta) method: 2x^2 - 3x - 5 = 0"
        run_one(prompt)


if __name__ == "__main__":
    main()

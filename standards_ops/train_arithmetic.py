#!/usr/bin/env python3
"""
Step 1 integer arithmetic: character-level decoder-only Transformer (CUDA/T4).

Self-contained script that:
  1. Generates a strictly held-out train/val dataset of signed integer arithmetic
     (+, -, *, integer division) and saves them as .jsonl files.
  2. Trains a small causal Transformer from scratch (FP16 AMP for T4).
  3. Evaluates per-operation exact-match accuracy each epoch (batched greedy
     generation), prints decoded sample predictions, and saves the best
     checkpoint + standalone vocab/config JSON for later loading.

Target digit order: reversed (ones place first) with explicit sign tokens.
Division target format: "q=<signed reversed digits> r=<signed reversed digits>".
No math fallbacks / programmatic checkers exist in the model forward/generate path.
"""
import argparse
import json
import os
import random
import re
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PAD_TOKEN = "<PAD>"
EOS_TOKEN = "<EOS>"
OPS = ["+", "-", "*", "/"]


# ==========================================
# Arithmetic formatting / decoding (data + eval display only)
# ==========================================
def rev_digits(n: int) -> str:
    return str(abs(int(n)))[::-1]


def signed_rev(n: int) -> str:
    return ("+" if n >= 0 else "-") + rev_digits(n)


def divmod_trunc(a: int, b: int):
    """Integer division truncated toward zero; remainder has sign of a."""
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    r = a - b * q
    return q, r


def compute_result(op: str, a: int, b: int):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return divmod_trunc(a, b)
    raise ValueError(f"unknown op {op!r}")


def format_prompt(op: str, a: int, b: int) -> str:
    return f"{a} {op} {b} = "


def format_target(op: str, a: int, b: int) -> str:
    if op == "/":
        q, r = divmod_trunc(a, b)
        return f"q={signed_rev(q)} r={signed_rev(r)}"
    return signed_rev(compute_result(op, a, b))


def decode_target(op: str, text: str):
    """Parse reversed target back to integer(s). Returns None if malformed."""
    text = text.strip()
    if op == "/":
        m = re.fullmatch(r"q=([+-])(\d+) r=([+-])(\d+)", text)
        if not m:
            return None
        q = int(m.group(2)[::-1]) * (1 if m.group(1) == "+" else -1)
        r = int(m.group(4)[::-1]) * (1 if m.group(3) == "+" else -1)
        return q, r
    m = re.fullmatch(r"([+-])(\d+)", text)
    if not m:
        return None
    return int(m.group(2)[::-1]) * (1 if m.group(1) == "+" else -1)


def human_readable(op: str, a: int, b: int, target_text: str) -> str:
    v = decode_target(op, target_text)
    if v is None:
        return f"{a} {op} {b} = <unparseable {target_text!r}>"
    if op == "/":
        q, r = v
        return f"{a} / {b} = q={q} r={r}"
    return f"{a} {op} {b} = {v}"


# ==========================================
# Dataset generation
# ==========================================
def _magnitude_tiers(lo: int, hi: int):
    """Digit-length tiers (1, 2, full) used to make easy cases frequent in training."""
    m = max(abs(lo), abs(hi))
    if m >= 100:
        return [9, 99, m], [0.20, 0.20, 0.60]
    if m >= 10:
        return [9, m], [0.30, 0.70]
    return [max(1, m)], [1.0]


def sample_operand(rng: random.Random, lo: int, hi: int, tiered: bool) -> int:
    if not tiered:
        return rng.randint(lo, hi)
    caps, probs = _magnitude_tiers(lo, hi)
    cap = rng.choices(caps, weights=probs, k=1)[0]
    a, b = max(lo, -cap), min(hi, cap)
    if a > b:
        return rng.randint(lo, hi)
    return rng.randint(a, b)


def generate_split(rng: random.Random, size: int, lo: int, hi: int, forbidden: set,
                   tiered: bool = False, op_weights=None):
    out = []
    seen = set(forbidden)
    weights = op_weights if op_weights is not None else [1.0] * len(OPS)
    while len(out) < size:
        op = rng.choices(OPS, weights=weights, k=1)[0]
        a = sample_operand(rng, lo, hi, tiered)
        b = sample_operand(rng, lo, hi, tiered)
        if op == "/" and b == 0:
            continue  # skip division by zero
        key = (op, a, b)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "op": op,
                "a": a,
                "b": b,
                "prompt": format_prompt(op, a, b),
                "target": format_target(op, a, b),
            }
        )
    return out


def save_jsonl(path: str, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def build_vocab(records):
    chars = set("0123456789+-*/= qr")
    for r in records:
        chars.update(r["prompt"])
        chars.update(r["target"])
    chars.update([PAD_TOKEN, EOS_TOKEN])
    # Deterministic order: specials first, then sorted single characters.
    vocab = [PAD_TOKEN, EOS_TOKEN] + sorted(c for c in chars if c not in (PAD_TOKEN, EOS_TOKEN))
    return vocab


# ==========================================
# Pre-tokenized fixed-length dataset (no per-batch python padding overhead)
# ==========================================
class PaddedArithmeticDataset(Dataset):
    def __init__(self, records, char2idx, seq_len):
        n = len(records)
        self.seq_len = seq_len
        self.inputs = torch.full((n, seq_len - 1), char2idx[PAD_TOKEN], dtype=torch.long)
        self.targets = torch.full((n, seq_len - 1), char2idx[PAD_TOKEN], dtype=torch.long)
        self.masks = torch.zeros((n, seq_len - 1), dtype=torch.float32)
        self.prompt_lengths = []

        for i, r in enumerate(records):
            prompt_ids = [char2idx[c] for c in r["prompt"]]
            target_ids = [char2idx[c] for c in r["target"]]
            ids = prompt_ids + target_ids + [char2idx[EOS_TOKEN]]
            pl = len(prompt_ids)
            self.prompt_lengths.append(pl)
            L = min(len(ids), seq_len)
            self.inputs[i, : L - 1] = torch.tensor(ids[:-1][: L - 1], dtype=torch.long)
            self.targets[i, : L - 1] = torch.tensor(ids[1:][: L - 1], dtype=torch.long)
            # Predict only target tokens (incl. EOS); never train on prompt tokens.
            start = pl - 1
            end = L - 1
            if end > start:
                self.masks[i, start:end] = 1.0

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx], self.masks[idx]


# ==========================================
# Decoder-only Transformer
# ==========================================
class ArithmeticTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=4, n_heads=4, ffn=1024,
                 max_seq_len=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        _, t = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.drop(h)
        # Explicit causal mask (works across torch versions with the encoder stack).
        causal_mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
        h = self.transformer(h, mask=causal_mask, is_causal=True)
        h = self.norm(h)
        return self.head(h)


# ==========================================
# Evaluation (batched greedy generation)
# ==========================================
@torch.no_grad()
def evaluate(model, records, prompt_lengths, char2idx, idx2char, device,
             batch_size=256, max_new_tokens=24, use_amp=True):
    model.eval()
    groups = {}
    for i, pl in enumerate(prompt_lengths):
        groups.setdefault(pl, []).append(i)

    pred_text = [""] * len(records)
    eos_id = char2idx[EOS_TOKEN]

    # Group by prompt length so batches can greedily generate contiguously.
    for pl in sorted(groups):
        idxs = groups[pl]
        for s in range(0, len(idxs), batch_size):
            batch_idx = idxs[s: s + batch_size]
            x = torch.tensor(
                [[char2idx[c] for c in records[i]["prompt"]] for i in batch_idx],
                dtype=torch.long,
                device=device,
            )
            done = torch.zeros(len(batch_idx), dtype=torch.bool, device=device)
            gens = [[] for _ in batch_idx]
            for _ in range(max_new_tokens):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                nxt = logits[:, -1, :].argmax(dim=-1)
                x = torch.cat([x, nxt.unsqueeze(1)], dim=1)
                for j, t in enumerate(nxt.tolist()):
                    if done[j]:
                        continue
                    if t == eos_id:
                        done[j] = True
                    else:
                        gens[j].append(t)
                if bool(done.all()):
                    break
            for j, i in enumerate(batch_idx):
                pred_text[i] = "".join(idx2char[t] for t in gens[j]).strip()

    correct = 0
    per_op_total = {op: 0 for op in OPS}
    per_op_correct = {op: 0 for op in OPS}
    for i, r in enumerate(records):
        op = r["op"]
        per_op_total[op] += 1
        if pred_text[i] == r["target"]:
            correct += 1
            per_op_correct[op] += 1

    per_op = {
        op: (per_op_correct[op] / per_op_total[op]) if per_op_total[op] else 0.0
        for op in OPS
    }

    samples = []
    for op in OPS:
        shown = 0
        for i, r in enumerate(records):
            if r["op"] != op:
                continue
            pred = pred_text[i]
            samples.append(
                {
                    "op": op,
                    "prompt": r["prompt"],
                    "expected_target": r["target"],
                    "predicted_target": pred,
                    "correct": pred == r["target"],
                    "expected_human": human_readable(op, r["a"], r["b"], r["target"]),
                    "predicted_human": human_readable(op, r["a"], r["b"], pred),
                }
            )
            shown += 1
            if shown >= 3:
                break

    model.train()
    return {
        "exact_match": correct / max(1, len(records)),
        "per_op": per_op,
        "samples": samples,
    }


# ==========================================
# Main
# ==========================================
def parse_args():
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run")
    p = argparse.ArgumentParser(description="Step 1 integer arithmetic Transformer (T4/CUDA)")
    # Data
    p.add_argument("--out-dir", default=default_out)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-value", type=int, default=-999)
    p.add_argument("--max-value", type=int, default=999)
    p.add_argument("--train-size", type=int, default=120000)
    p.add_argument("--val-size", type=int, default=4000)
    # Training-distribution shaping (val stays uniform over the full range)
    p.add_argument("--tiered-digits", action=argparse.BooleanOptionalAction, default=True,
                   help="Train on mixed 1/2/3-digit magnitudes so easy cases are frequent")
    p.add_argument("--mul-weight", type=float, default=2.0,
                   help="Relative sampling weight of '*' in train split")
    # Model
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--ffn", type=int, default=1536)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-seq-len", type=int, default=64)
    # Training
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    use_amp = bool(args.amp and device.type == "cuda")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"AMP: {use_amp}")

    out_dir = os.path.abspath(args.out_dir)
    data_dir = os.path.join(out_dir, "data")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---- 1. Generate / save dataset ----
    rng = random.Random(args.seed)
    train_op_weights = [1.0, 1.0, max(1e-6, args.mul_weight), 1.0]
    train_records = generate_split(
        rng, args.train_size, args.min_value, args.max_value, set(),
        tiered=args.tiered_digits, op_weights=train_op_weights,
    )
    train_keys = {(r["op"], r["a"], r["b"]) for r in train_records}
    # Validation is always uniform over the full range and strictly held out.
    val_records = generate_split(
        rng, args.val_size, args.min_value, args.max_value, train_keys,
        tiered=False, op_weights=None,
    )
    overlap = train_keys & {(r["op"], r["a"], r["b"]) for r in val_records}
    assert not overlap, f"train/val overlap: {len(overlap)}"

    train_path = os.path.join(data_dir, "train.jsonl")
    val_path = os.path.join(data_dir, "val.jsonl")
    save_jsonl(train_path, train_records)
    save_jsonl(val_path, val_records)

    def op_counts(recs):
        return {op: sum(1 for r in recs if r["op"] == op) for op in OPS}

    print(f"Saved train: {train_path} ({len(train_records)}) per-op={op_counts(train_records)}")
    print(f"Saved val:   {val_path} ({len(val_records)}) per-op={op_counts(val_records)}")

    # ---- Vocab + fixed-length tensors ----
    vocab = build_vocab(train_records + val_records)
    char2idx = {c: i for i, c in enumerate(vocab)}
    idx2char = {i: c for i, c in enumerate(vocab)}

    all_records = train_records + val_records
    max_tokens = max(
        len(r["prompt"]) + len(r["target"]) + 1 for r in all_records
    )
    seq_len = max_tokens
    model_max_seq_len = max(args.max_seq_len, seq_len, max(len(r["prompt"]) for r in all_records) + args.max_new_tokens)
    print(f"Vocab size: {len(vocab)} | max tokens/sample: {max_tokens} | model_max_seq_len: {model_max_seq_len}")

    train_ds = PaddedArithmeticDataset(train_records, char2idx, seq_len)
    val_prompt_lengths = [len(r["prompt"]) for r in val_records]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    # ---- Model ----
    model_kwargs = dict(
        vocab_size=len(vocab),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn=args.ffn,
        max_seq_len=model_max_seq_len,
        dropout=args.dropout,
    )
    model = ArithmeticTransformer(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params | {model_kwargs}")

    config = {
        "vocab": vocab,
        "pad_token": PAD_TOKEN,
        "eos_token": EOS_TOKEN,
        "model": model_kwargs,
        "data": {
            "ops": OPS,
            "min_value": args.min_value,
            "max_value": args.max_value,
            "train_size": args.train_size,
            "val_size": args.val_size,
            "target_digit_order": "reversed (ones place first) with explicit sign",
            "division_target_format": "q=<signed reversed digits> r=<signed reversed digits>",
            "seq_len": seq_len,
            "train_tiered_digits": args.tiered_digits,
            "train_op_weights": dict(zip(OPS, train_op_weights)),
            "val_sampling": "uniform full range, strictly held out",
        },
        "seed": args.seed,
    }
    config_path = os.path.join(out_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved vocab/config: {config_path}")

    # ---- Optimization ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = int(total_steps * args.warmup_frac)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + torch.cos(torch.tensor(3.141592653589793 * min(1.0, progress)))).item()

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=char2idx[PAD_TOKEN], reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    results = {"epochs": [], "config_path": config_path}
    best_val = -1.0
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")
    results_path = os.path.join(out_dir, "results.json")

    started = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        total_loss = 0.0
        n_batches = 0

        for inputs, targets, masks in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
                loss_tok = criterion(logits.reshape(-1, len(vocab)), targets.reshape(-1))
                loss = (loss_tok * masks.reshape(-1)).sum() / (masks.sum() + 1e-8)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_batches += 1

        train_loss = total_loss / max(1, n_batches)
        eval_res = evaluate(
            model, val_records, val_prompt_lengths, char2idx, idx2char,
            device=device, batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens, use_amp=use_amp,
        )

        ep_time = time.time() - ep_start
        val_em = eval_res["exact_match"]
        results["epochs"].append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_exact_match": val_em,
                "per_op": eval_res["per_op"],
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": ep_time,
                "samples": eval_res["samples"],
            }
        )
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

        per_op_str = " ".join(f"{op}={eval_res['per_op'][op]*100:6.2f}%" for op in OPS)
        print(
            f"Epoch {epoch:3d}/{args.epochs} | loss={train_loss:.4f} | "
            f"val_exact={val_em*100:.2f}% | {per_op_str} | {ep_time:.1f}s"
        )

        if val_em > best_val:
            best_val = val_em
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_exact_match": val_em,
                    "per_op": eval_res["per_op"],
                },
                best_path,
            )
            print(f"  Saved best checkpoint -> {best_path} (val_exact={val_em*100:.2f}%)")

        # Print decoded samples from the latest eval (human-readable order)
        if epoch == 1 or epoch == args.epochs or epoch % 5 == 0 or val_em >= best_val:
            for s in eval_res["samples"]:
                print(
                    f"  [{s['op']}] {s['expected_human']} | predicted: {s['predicted_human']} "
                    f"| ok={s['correct']}"
                )

    total_time = time.time() - started
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "epoch": args.epochs,
            "val_exact_match": results["epochs"][-1]["val_exact_match"],
            "per_op": results["epochs"][-1]["per_op"],
        },
        last_path,
    )
    results["best_val_exact_match"] = best_val
    results["best_checkpoint"] = best_path
    results["total_seconds"] = total_time
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone in {total_time/60:.1f} min | best val exact-match={best_val*100:.2f}%")
    print(f"Best checkpoint: {best_path}")
    print(f"Results: {results_path}")


if __name__ == "__main__":
    main()

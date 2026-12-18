import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset

# ==========================================
# 1. CHARACTER TOKENIZER & VOCABULARY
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
# 2. PRETOKENIZE / PAD ONCE
# ==========================================
def build_pretokenized(jsonl_file, cap=None, cache_path="pretokenized.pt"):
    samples = []
    lengths = []
    dropped = 0
    with open(jsonl_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            tokens = encode(data["instruction"]) + [SEP_IDX] + encode(data["output"]) + [EOS_IDX]
            samples.append(tokens)
            lengths.append(len(tokens))

    if not lengths:
        raise RuntimeError(f"No samples found in {jsonl_file}")

    lengths_t = torch.tensor(lengths)
    # 99th percentile length cap
    p99 = int(torch.quantile(lengths_t.float(), 0.99).item())
    max_seen = int(lengths_t.max().item())
    if cap is None:
        cap = min(512, max(64, p99))
    # make cap at least p99 but not above 512; also ensure it fits actual max if smaller
    print(f"Token lengths: min={int(lengths_t.min())}, p50={int(torch.quantile(lengths_t.float(),0.5).item())}, p99={p99}, max={max_seen}")
    print(f"Using max_len cap={cap}")

    kept = []
    for tokens in samples:
        if len(tokens) <= cap:
            kept.append(tokens)
        else:
            dropped += 1

    n = len(kept)
    seq_len = cap - 1  # input/target length after shift
    inputs = torch.full((n, seq_len), PAD_IDX, dtype=torch.long)
    targets = torch.full((n, seq_len), PAD_IDX, dtype=torch.long)
    masks = torch.zeros((n, seq_len), dtype=torch.float32)

    for i, seq in enumerate(kept):
        inp = seq[:-1]
        tgt = seq[1:]
        L = len(inp)
        inputs[i, :L] = torch.tensor(inp, dtype=torch.long)
        targets[i, :L] = torch.tensor(tgt, dtype=torch.long)
        sep_pos = seq.index(SEP_IDX)  # SEP is in input positions
        # mask targets from sep_pos onward (predict output tokens)
        end = min(len(seq) - 1, seq_len)
        if sep_pos < end:
            masks[i, sep_pos:end] = 1.0

    payload = {
        "inputs": inputs,
        "targets": targets,
        "masks": masks,
        "cap": cap,
        "max_seen": max_seen,
        "p99": p99,
        "kept": n,
        "dropped": dropped,
    }
    torch.save(payload, cache_path)
    print(f"Pre-tokenized: kept={n}, dropped={dropped}, cap={cap} -> saved {cache_path}")
    return payload


def load_pretokenized(jsonl_file, cache_path="pretokenized.pt", force_rebuild=False):
    if (not force_rebuild) and os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu")
        # basic sanity: check size matches expectation? just load
        print(f"Loaded pretokenized cache: {cache_path} (kept={payload['kept']}, cap={payload['cap']})")
        return payload
    return build_pretokenized(jsonl_file, cap=None, cache_path=cache_path)


# ==========================================
# 3. MINI TRANSFORMER ARCHITECTURE
# ==========================================
class MathTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=3, max_seq_len=512):
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=512, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        b, t = x.size()
        pos = torch.arange(0, t, device=x.device).unsqueeze(0)
        x = self.token_emb(x) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
        out = self.transformer(x, mask=causal_mask, is_causal=True)
        logits = self.head(out)
        return logits


# ==========================================
# 4. TRAINING LOOP
# ==========================================
@torch.no_grad()
def quick_accuracy(model, dataloader, device, max_batches=10, use_amp=False):
    model.eval()
    total_correct = 0
    total_count = 0
    for bi, (inputs, targets, loss_masks) in enumerate(dataloader):
        if bi >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        loss_masks = loss_masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(inputs)
        preds = logits.argmax(dim=-1)
        mask = loss_masks > 0.5
        total_correct += ((preds == targets) & mask).sum().item()
        total_count += mask.sum().item()
    model.train()
    return (total_correct / total_count) if total_count > 0 else 0.0


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_path = "quadratic_cot_dataset.jsonl"
    if not os.path.exists(data_path):
        data_path = "100_minor_quadratic_cot_dataset.jsonl"
    print(f"Dataset: {data_path}")

    # Pretokenize/pad once into a saved tensor file before the epoch loop
    cache_path = "pretokenized.pt"
    payload = build_pretokenized(data_path, cap=None, cache_path=cache_path)

    inputs = payload["inputs"]
    targets = payload["targets"]
    masks = payload["masks"]
    cap = int(payload["cap"])
    n = int(payload["kept"])
    print(f"Tensor shapes: inputs={tuple(inputs.shape)}, targets={tuple(targets.shape)}, masks={tuple(masks.shape)}")

    ds = TensorDataset(inputs, targets, masks)

    use_amp = device.type == "cuda"  # FP16 on CUDA (T4 tensor cores)
    batch_size = 256 if device.type == "cuda" else 8
    num_workers = 2 if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"
    persistent_workers = num_workers > 0

    dataloader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = MathTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        nhead=4,
        num_layers=3,
        max_seq_len=512,
    ).to(device)

    epochs = 20
    lr = 3e-3 if batch_size >= 128 else 2e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction="none", ignore_index=PAD_IDX)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Config: epochs={epochs}, batch_size={batch_size}, lr={lr}, amp={use_amp}, "
          f"num_workers={num_workers}, pin_memory={pin_memory}, persistent_workers={persistent_workers}, cap={cap}")

    model.train()

    epoch_times = []
    start_all = time.time()
    best_acc = -1.0

    for epoch in range(epochs):
        epoch_start = time.time()
        total_loss = 0.0
        n_batches = 0
        for inputs_b, targets_b, masks_b in dataloader:
            inputs_b = inputs_b.to(device, non_blocking=True)
            targets_b = targets_b.to(device, non_blocking=True)
            masks_b = masks_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(inputs_b)
                loss = criterion(logits.view(-1, VOCAB_SIZE), targets_b.view(-1))
                loss = (loss * masks_b.view(-1)).sum() / (masks_b.sum() + 1e-8)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = epochs - (epoch + 1)
        eta_seconds = avg_epoch_time * remaining_epochs
        eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_all))
        avg_loss = total_loss / max(1, n_batches)

        # quick accuracy check
        acc_str = ""
        do_acc = (epoch + 1) in (5, 10, 15, 20) or (epoch + 1) >= 15
        acc = None
        if do_acc:
            acc = quick_accuracy(model, dataloader, device, max_batches=30, use_amp=use_amp)
            acc_str = f" | acc~{acc*100:.2f}%"
            ckpt = f"math_transformer_ckpt_e{epoch+1}.pt"
            torch.save(model.state_dict(), ckpt)
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), "math_transformer_best.pt")
                acc_str += " (best)"

        if (epoch + 1) % 5 == 0 or epoch < 3 or acc_str:
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f}{acc_str} | "
                  f"Epoch: {epoch_time:.2f}s | Elapsed: {elapsed_str} | ETA: {eta_str}")

        # Early stop if very good after epoch 15
        if best_acc >= 0.995 and (epoch + 1) >= 15:
            print(f"Early stopping at epoch {epoch+1} (best acc {best_acc*100:.2f}%)")
            break

    total_time = time.time() - start_all
    print(f"\nTraining complete in {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
    # load best if exists
    if os.path.exists("math_transformer_best.pt"):
        model.load_state_dict(torch.load("math_transformer_best.pt", map_location=device))
        print(f"Loaded best checkpoint (acc~{best_acc*100:.2f}%)")
    torch.save(model.state_dict(), "math_transformer.pt")
    print("Model saved to math_transformer.pt")
    return model


# ==========================================
# 5. INFERENCE / GENERATION
# ==========================================
def solve_equation(model, prompt, max_new_tokens=300):
    model.eval()
    device = next(model.parameters()).device

    input_tokens = encode(prompt) + [SEP_IDX]
    x = torch.tensor([input_tokens], dtype=torch.long).to(device)

    for _ in range(max_new_tokens):
        if x.size(1) >= 512:
            break
        with torch.no_grad():
            logits = model(x)
            next_token_logits = logits[0, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).item()

        if next_token == EOS_IDX:
            break

        x = torch.cat([x, torch.tensor([[next_token]], device=device)], dim=1)

    generated = decode(x[0].tolist()[len(input_tokens):])
    return generated


if __name__ == "__main__":
    trained_model = train()

    test_prompt = "Solve the quadratic equation using the Discriminant (Delta) method: 2x^2 - 3x - 5 = 0"
    print("\n--- INFERENCE TEST ---")
    print("Prompt:", test_prompt)
    print("Generated Steps:\n", solve_equation(trained_model, test_prompt))

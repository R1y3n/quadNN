import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Use all 4 threads for CPU; harmless when using GPU
try:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
except RuntimeError:
    pass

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
# 2. DATASET & DATALOADER (pre-tokenized)
# ==========================================
class QuadraticDataset(Dataset):
    def __init__(self, jsonl_file, max_len=256):
        self.samples = []
        self.max_len = max_len
        dropped = 0
        max_seen = 0

        with open(jsonl_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                tokens = encode(data["instruction"]) + [SEP_IDX] + encode(data["output"]) + [EOS_IDX]
                max_seen = max(max_seen, len(tokens))
                if len(tokens) <= max_len:
                    # pre-pack as tensors (unpadded) to save CPU work later
                    self.samples.append(torch.tensor(tokens, dtype=torch.long))
                else:
                    dropped += 1

        print(f"Loaded {len(self.samples)} samples (dropped {dropped} > {max_len} tokens, max_seen={max_seen})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def pad_collate(batch):
    # batch is list of 1D long tensors
    max_len = max(int(s.numel()) for s in batch)
    bsz = len(batch)
    padded_input = torch.full((bsz, max_len - 1), PAD_IDX, dtype=torch.long)
    padded_target = torch.full((bsz, max_len - 1), PAD_IDX, dtype=torch.long)
    loss_masks = torch.zeros((bsz, max_len - 1), dtype=torch.float32)

    for i, seq_t in enumerate(batch):
        seq = seq_t.tolist()
        n = len(seq) - 1
        inp = seq[:-1]
        tgt = seq[1:]
        padded_input[i, :n] = torch.tensor(inp, dtype=torch.long)
        padded_target[i, :n] = torch.tensor(tgt, dtype=torch.long)
        if SEP_IDX in seq:
            sep_pos = seq.index(SEP_IDX)
            # predict tokens after SEP (targets positions from sep_pos onward)
            for j in range(sep_pos, len(seq) - 1):
                loss_masks[i, j] = 1.0

    return padded_input, padded_target, loss_masks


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
        with torch.cuda.amp.autocast(enabled=use_amp):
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
    if device.type == "cpu":
        print(f"Torch threads: intra={torch.get_num_threads()}, inter={torch.get_num_interop_threads()}")
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_path = "quadratic_cot_dataset.jsonl"
    try:
        dataset = QuadraticDataset(data_path, max_len=512)
    except FileNotFoundError:
        data_path = "100_minor_quadratic_cot_dataset.jsonl"
        dataset = QuadraticDataset(data_path, max_len=512)
    print(f"Dataset: {data_path} ({len(dataset)} samples)")

    # Determine actual max len in dataset for info
    actual_max = max(int(s.numel()) for s in dataset.samples) if len(dataset) > 0 else 0
    print(f"Actual max token length in kept samples: {actual_max}")

    use_amp = device.type == "cuda"  # FP16 on CUDA (T4 tensor cores)
    batch_size = 256 if device.type == "cuda" else 8
    num_workers = 4 if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=pad_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    model = MathTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        nhead=4,
        num_layers=3,
        max_seq_len=512,
    ).to(device)

    epochs = 60
    # Slightly higher LR for larger batch; AdamW handles it well.
    lr = 3e-3 if batch_size >= 128 else 2e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction="none", ignore_index=PAD_IDX)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print(f"Config: epochs={epochs}, batch_size={batch_size}, lr={lr}, amp={use_amp}, num_workers={num_workers}, pin_memory={pin_memory}")

    model.train()

    epoch_times = []
    start_all = time.time()
    best_acc = -1.0

    for epoch in range(epochs):
        epoch_start = time.time()
        total_loss = 0.0
        n_batches = 0
        for inputs, targets, loss_masks in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            loss_masks = loss_masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits.view(-1, VOCAB_SIZE), targets.view(-1))
                loss = (loss * loss_masks.view(-1)).sum() / (loss_masks.sum() + 1e-8)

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

        # quick accuracy check on a few batches (epochs 10-60) to decide early stop
        acc_str = ""
        do_acc = (epoch + 1) in (10, 15, 20, 25, 30, 40, 50, 60) or (epoch + 1) % 10 == 0
        if do_acc:
            acc = quick_accuracy(model, dataloader, device, max_batches=20, use_amp=use_amp)
            acc_str = f" | acc~{acc*100:.2f}%"
            # save checkpoint
            ckpt = f"math_transformer_ckpt_e{epoch+1}.pt"
            torch.save(model.state_dict(), ckpt)
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), "math_transformer_best.pt")
                acc_str += " (best)"

        if (epoch + 1) % 5 == 0 or epoch < 3 or acc_str:
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f}{acc_str} | "
                  f"Epoch: {epoch_time:.2f}s | Elapsed: {elapsed_str} | ETA: {eta_str}")

        # Early stop if very good
        if best_acc >= 0.995 and (epoch + 1) >= 20:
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

import json
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Use all 4 threads for CPU; harmless when using GPU
torch.set_num_threads(4)
torch.set_num_interop_threads(4)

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
# 2. DATASET & DATALOADER
# ==========================================
class QuadraticDataset(Dataset):
    def __init__(self, jsonl_file, max_len=512):
        self.samples = []
        self.max_len = max_len
        
        with open(jsonl_file, "r") as f:
            for line in f:
                data = json.loads(line)
                tokens = encode(data['instruction']) + [SEP_IDX] + encode(data['output']) + [EOS_IDX]
                
                if len(tokens) <= max_len:
                    self.samples.append(tokens)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def pad_collate(batch):
    max_len = max(len(s) for s in batch)
    padded_input = []
    padded_target = []
    loss_masks = []

    for seq in batch:
        pad_len = max_len - len(seq)
        
        inp = seq[:-1] + [PAD_IDX] * pad_len
        tgt = seq[1:] + [PAD_IDX] * pad_len
        
        mask = [0] * (max_len - 1)
        
        if SEP_IDX in seq:
            sep_pos = seq.index(SEP_IDX)
            for i in range(sep_pos, len(seq) - 1):
                mask[i] = 1

        padded_input.append(inp)
        padded_target.append(tgt)
        loss_masks.append(mask)

    return (
        torch.tensor(padded_input, dtype=torch.long),
        torch.tensor(padded_target, dtype=torch.long),
        torch.tensor(loss_masks, dtype=torch.float32)
    )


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
        
        causal_mask = torch.triu(torch.full((t, t), float('-inf'), device=x.device), diagonal=1)
        
        out = self.transformer(x, mask=causal_mask, is_causal=True)
        logits = self.head(out)
        return logits


# ==========================================
# 4. TRAINING LOOP (CPU FRIENDLY)
# ==========================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cpu":
        print(f"Torch threads: intra={torch.get_num_threads()}, inter={torch.get_num_interop_threads()}")
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_path = "quadratic_cot_dataset.jsonl"
    try:
        dataset = QuadraticDataset(data_path)
    except FileNotFoundError:
        data_path = "100_minor_quadratic_cot_dataset.jsonl"
        dataset = QuadraticDataset(data_path)
    print(f"Dataset: {data_path} ({len(dataset)} samples)")

    batch_size = 64 if device.type == "cuda" else 8
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=pad_collate, num_workers=0)

    model = MathTransformer(
        vocab_size=VOCAB_SIZE, 
        d_model=128, 
        nhead=4, 
        num_layers=3
    ).to(device)

    epochs = 40
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction='none', ignore_index=PAD_IDX)

    model.train()
    
    epoch_times = []
    start_all = time.time()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        total_loss = 0
        for inputs, targets, loss_masks in dataloader:
            inputs, targets, loss_masks = inputs.to(device), targets.to(device), loss_masks.to(device)
            
            logits = model(inputs)
            loss = criterion(logits.view(-1, VOCAB_SIZE), targets.view(-1))
            loss = (loss * loss_masks.view(-1)).sum() / (loss_masks.sum() + 1e-8)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        
        # ETA calculation
        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = epochs - (epoch + 1)
        eta_seconds = avg_epoch_time * remaining_epochs
        eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_all))

        if (epoch + 1) % 5 == 0 or epoch < 3:
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {total_loss/len(dataloader):.4f} | "
                  f"Epoch: {epoch_time:.2f}s | Elapsed: {elapsed_str} | ETA: {eta_str}")

    total_time = time.time() - start_all
    print(f"\nTraining complete in {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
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

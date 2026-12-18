import torch
import torch.nn as nn
import numpy as np

SPECIAL_TOKENS = ["<PAD>", "<EOS>", "<SEP>"]
CHARS = sorted(list("0123456789+-*/=^().,: abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_\n"))
VOCAB = SPECIAL_TOKENS + CHARS
PAD_IDX = VOCAB.index("<PAD>")
EOS_IDX = VOCAB.index("<EOS>")
SEP_IDX = VOCAB.index("<SEP>")
char2idx = {c: i for i, c in enumerate(VOCAB)}
idx2char = {i: c for i, c in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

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
        # x: (batch, seq)
        b, t = x.shape
        pos = torch.arange(0, t, device=x.device).unsqueeze(0)
        x = self.token_emb(x) + self.pos_emb(pos)
        # causal mask as float
        causal_mask = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
        out = self.transformer(x, mask=causal_mask, is_causal=True)
        logits = self.head(out)
        return logits

def main():
    device = torch.device("cpu")
    model = MathTransformer(vocab_size=VOCAB_SIZE, d_model=128, nhead=4, num_layers=3, max_seq_len=512).to(device)
    state = torch.load("math_transformer.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Dummy input (batch=1, seq_len=16)
    dummy = torch.randint(0, VOCAB_SIZE, (1, 16), dtype=torch.long)
    out_path = "math_transformer.onnx"

    # Try dynamo exporter first (better dynamic shape handling)
    try:
        export_out = torch.onnx.export(
            model,
            (dummy,),
            out_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch"), 1: torch.export.Dim("seq")}},
            dynamo=True,
        )
        print("Exported with dynamo=True")
    except Exception as e:
        print("Dynamo export failed:", e)
        print("Falling back to legacy export...")
        torch.onnx.export(
            model,
            dummy,
            out_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )
        print("Exported with legacy exporter")

    # Ensure single-file ONNX (no external data) for easy portability
    import onnx
    model_onnx = onnx.load(out_path, load_external_data=True)
    # inline any external tensors
    from onnx.external_data_helper import convert_model_to_external_data, load_external_data_for_model
    # If exported with external data, it may have created .data file; re-save as single file
    try:
        onnx.save_model(model_onnx, out_path, save_as_external_data=False)
        print("Saved as single ONNX file (no external data)")
    except TypeError:
        # older onnx API
        onnx.save(model_onnx, out_path)
        print("Saved ONNX file")

    # sanity check
    import onnxruntime as ort
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    for sl in [5, 16, 32]:
        inp = np.arange(sl, dtype=np.int64).reshape(1, sl) % VOCAB_SIZE
        logits = sess.run(None, {"input_ids": inp})[0]
        print(f"ONNX output shape for seq={sl}:", logits.shape)

    # Compare to torch for a small case
    inp_t = torch.randint(0, VOCAB_SIZE, (1, 10), dtype=torch.long)
    with torch.no_grad():
        torch_logits = model(inp_t).numpy()
    onnx_logits = sess.run(None, {"input_ids": inp_t.numpy()})[0]
    max_diff = np.abs(torch_logits - onnx_logits).max()
    print("Max abs diff torch vs onnx:", max_diff)

if __name__ == "__main__":
    main()

# Write new text with the trained model.
# Run:  python infer.py
#       python infer.py "The old prince" 0.8     (your own start text, temperature)
import json
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- settings (they must match the trained weights) ----------
block_size = 256  # T: the model reads at most 256 characters
n_embd = 384      # d: size of the vector for each character
n_head = 6        # attention heads
n_layer = 5       # number of blocks
head_size = n_embd // n_head
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- vocabulary (the list of characters the model knows) ----------
folder = Path(__file__).resolve().parent / "weights"
chars = json.load(open(folder / "vocab.json", encoding="utf-8"))
vocab_size = len(chars)  # 75
char_to_id = {ch: i for i, ch in enumerate(chars)}

def encode(s):
    return [char_to_id[ch] for ch in s if ch in char_to_id]  # skip unknown characters

def decode(ids):
    return "".join(chars[i] for i in ids)

# ---------- model (same code as notebooks/02_train_and_plot.ipynb) ----------
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, h):  # h: (B, T, 384)
        B, T, C = h.shape
        q, k, v = self.qkv(h).split(n_embd, dim=2)  # each (B, T, 384)
        q = q.view(B, T, n_head, head_size).transpose(1, 2)  # (B, 6, T, 64)
        k = k.view(B, T, n_head, head_size).transpose(1, 2)
        v = v.view(B, T, n_head, head_size).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / head_size ** 0.5  # (B, 6, T, T)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        out = scores.softmax(dim=-1) @ v  # (B, 6, T, 64)
        return self.proj(out.transpose(1, 2).reshape(B, T, C))  # (B, T, 384)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd)
        self.fc2 = nn.Linear(4 * n_embd, n_embd)

    def forward(self, h):  # (B, T, 384)
        return self.fc2(F.gelu(self.fc1(h)))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = Attention()
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP()

    def forward(self, h):  # (B, T, 384)
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, x):  # x: (B, T) character ids
        h = self.token_embedding(x) + self.position_embedding(torch.arange(x.shape[1], device=x.device))
        return self.head(self.ln_final(self.blocks(h)))  # (B, T, 75)

# ---------- load the weights ----------
model = GPT().to(device)
model.load_state_dict(torch.load(folder / "best.pt", map_location=device))
model.eval()

# ---------- write text ----------
prompt = sys.argv[1] if len(sys.argv) > 1 else "The old prince"
temperature = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8  # low = safe text, high = random text
n_new = 400  # how many new characters to write

ids = encode(prompt) or [0]  # if the prompt is empty, start with a new line
x = torch.tensor([ids], device=device)  # (1, len(prompt))

with torch.no_grad():
    for _ in range(n_new):
        logits = model(x[:, -block_size:])  # only the last 256 characters fit
        probs = (logits[:, -1, :] / temperature).softmax(dim=-1)  # (1, 75)
        x = torch.cat([x, torch.multinomial(probs, 1)], dim=1)  # add one new character

print(decode(x[0].tolist()))

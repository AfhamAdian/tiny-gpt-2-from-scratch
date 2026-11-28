# Test the trained model: measure val loss, then generate text from prompts.
# Run:  .venv/bin/python src/infer.py
#       .venv/bin/python src/infer.py "The old prince" 0.8      (your own prompt, temperature)
import sys
import torch
from gpt import GPT, get_batch, encode, decode, device, block_size, char_to_id, ROOT

model = GPT().to(device)
model.load_state_dict(torch.load(ROOT / "results/weights/best.pt"))
model.eval()

# ---------- 1. how good is it on text it never trained on? ----------
losses = []
with torch.no_grad():
    for _ in range(100):
        x, y = get_batch("val")
        _, loss = model(x, y)
        losses.append(loss.item())
val_loss = sum(losses) / len(losses)
print(f"val loss: {val_loss:.3f}  (random guessing would be {torch.log(torch.tensor(75.0)):.2f})")
print(f"perplexity: {torch.exp(torch.tensor(val_loss)):.1f}  (= it is as unsure as choosing between this many characters)\n")

# ---------- 2. write text ----------
@torch.no_grad()
def write(prompt, n_new=400, temperature=0.8):
    prompt = "".join(ch for ch in prompt if ch in char_to_id)  # skip unknown characters
    x = torch.tensor([encode(prompt)], device=device)
    for _ in range(n_new):
        logits, _ = model(x[:, -block_size:])
        logits = logits[:, -1, :] / temperature         # low temperature = safer, high = more random
        probs = logits.softmax(dim=-1)
        x = torch.cat([x, torch.multinomial(probs, 1)], dim=1)
    return decode(x[0].tolist())

if len(sys.argv) > 1:
    prompts = [sys.argv[1]]
    temperature = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    temperatures = [temperature]
else:
    prompts = ["The old prince", "\"I do not understand,\" said Levin", "When I was a child, my mother"]
    temperatures = [0.5, 1.0]

for prompt in prompts:
    for t in temperatures:
        print(f"--- prompt: {prompt!r}, temperature: {t} ---")
        print(write(prompt, temperature=t))
        print()

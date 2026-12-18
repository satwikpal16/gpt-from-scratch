"""Train the character-level GPT.   python train.py --data input.txt"""
import argparse, os, urllib.request, torch
from model import GPT

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

p = argparse.ArgumentParser()
p.add_argument("--data", default="input.txt")
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--block_size", type=int, default=256)
p.add_argument("--n_embd", type=int, default=384)
p.add_argument("--n_head", type=int, default=6)
p.add_argument("--n_layer", type=int, default=6)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--max_iters", type=int, default=5000)
p.add_argument("--eval_interval", type=int, default=500)
p.add_argument("--eval_iters", type=int, default=200)
p.add_argument("--out", default="gpt.pt")
a = p.parse_args()

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
if not os.path.exists(a.data):
    print("Downloading Tiny Shakespeare..."); urllib.request.urlretrieve(URL, a.data)
text = open(a.data, encoding="utf-8").read()

# Tokenizer: characters <-> integers
chars = sorted(set(text)); vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data)); train_data, val_data = data[:n], data[n:]


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - a.block_size, (a.batch_size,))
    x = torch.stack([d[i:i + a.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + a.block_size + 1] for i in ix])   # targets shifted by one
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    model.eval(); out = {}
    for s in ("train", "val"):
        out[s] = sum(model(*get_batch(s))[1].item() for _ in range(a.eval_iters)) / a.eval_iters
    model.train(); return out


model = GPT(vocab_size, a.n_embd, a.n_head, a.n_layer, a.block_size, a.dropout).to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters | device: {device}")
opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

for it in range(a.max_iters + 1):
    if it % a.eval_interval == 0:
        l = estimate_loss(); print(f"step {it}: train {l['train']:.4f} | val {l['val']:.4f}")
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

torch.save({"model": model.state_dict(), "chars": chars, "config": vars(a)}, a.out)
print("Saved", a.out)
ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(("".join(chars[i] for i in model.generate(ctx, 500)[0].tolist())))

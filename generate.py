"""Sample text from a trained checkpoint.   python generate.py --tokens 1000 --prompt "ROMEO:" """
import argparse, torch
from model import GPT

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="gpt.pt"); p.add_argument("--tokens", type=int, default=500)
p.add_argument("--prompt", default="\n"); p.add_argument("--temperature", type=float, default=0.8)
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location=device); c = ck["config"]; chars = ck["chars"]
stoi = {ch: i for i, ch in enumerate(chars)}
model = GPT(len(chars), c["n_embd"], c["n_head"], c["n_layer"], c["block_size"], c["dropout"]).to(device)
model.load_state_dict(ck["model"]); model.eval()
idx = torch.tensor([[stoi[ch] for ch in a.prompt if ch in stoi]], device=device)
print("".join(chars[i] for i in model.generate(idx, a.tokens, a.temperature)[0].tolist()))

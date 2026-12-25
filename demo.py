import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
from pathlib import Path
from html import escape

from transformer_blocks import Block



corpus = [
    "hello friends how are you",
    "the tea is very hot",
    "my name is Aarohi",
    "the roads of Delhi are busy",
    "it is raining in Mumbai",
    "the train is late again",
    "i love eating samosas and drinking tea",
    "holi is my favorite festival",
    "diwali brings lights and sweets",
    "india won the cricket match"
]

corpus = [s + " <END>" for s in corpus]
text = " ".join(corpus)

words = sorted(set(text.split()))

vocab_size = len(words)

word2idx = {w: i for i, w in enumerate(words)}

idx2word = {i: w for w, i in word2idx.items()} 

data = torch.tensor([word2idx[w] for w in text.split()], dtype=torch.long)

block_size = 6 
embedding_dim = 32
n_heads = 2  
n_layers = 2 
lr = 1e-3 
epochs = 1500  


def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))  
    x = torch.stack([data[i:i+block_size] for i in ix])  
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) 
    return x, y




class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim) 

        self.position_embedding = nn.Embedding(block_size, embedding_dim) 
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)]) 

        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size) 

    def forward(self, idx, targets=None):
        B, T = idx.shape 
        tok_emb = self.token_embedding(idx) 
        
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb  
        x = self.blocks(x) 
        x = self.ln_f(x)
        logits = self.head(x) 
        loss = None
        if targets is not None:
            B, T, C = logits.shape 
            loss = F.cross_entropy(logits.reshape(B*T, C), targets.reshape(B*T)) 
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
            if idx.size(0)==1 and next_idx.item()==word2idx["<END>"]:
                break
        return idx

def train(steps, seed, prompt):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = TinyGPT()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        _, loss = model(*get_batch())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    context = torch.tensor([[word2idx[w] for w in prompt.split()]])
    out = model.generate(context, max_new_tokens=15)
    return losses, " ".join(idx2word[int(i)] for i in out[0] if idx2word[int(i)] != "<END>")


def report(losses, seed, output):
    peak = max(max(losses), 1e-8)
    points = " ".join(f"{i*900/max(1,len(losses)-1):.2f},{230-v*220/peak:.2f}"
                      for i,v in enumerate(losses))
    return f"""<!doctype html><meta charset="utf-8"><title>Tiny-GPT training report</title>
<style>body{{background:#181527;color:#faf7ff;max-width:960px;margin:6vh auto;padding:0 5%;font:17px system-ui}}header{{letter-spacing:3px;color:#bba6ff}}h1{{font-size:44px;margin:18px 0}}main{{display:flex;gap:18px;flex-wrap:wrap}}section,article{{background:#27233e;border-radius:16px;padding:22px;flex:1}}b{{display:block;font-size:30px}}article{{margin:18px 0}}svg{{display:block;width:100%;margin:10px 0}}span{{float:right}}code{{color:#a3ffe3;font-size:22px}}</style>
<header>TINY-GPT &nbsp; / &nbsp; TRAINING RUN</header><h1>Next-word prediction</h1>
<main><section>Steps<b>{len(losses):,}</b></section><section>Initial loss<b>{losses[0]:.4f}</b></section><section>Final batch loss<b>{losses[-1]:.4f}</b></section></main>
<article><span>Seed {seed}</span>Training cross-entropy
<svg role="img" aria-label="Training loss by step" viewBox="0 0 900 240">
<path d="M0 10H900M0 65H900M0 120H900M0 175H900M0 230H900" stroke="#514966"/>
<polyline fill="none" stroke="#b499ff" stroke-width="2" points="{points}"/></svg>
<span>Step {len(losses)}</span>Step 1</article>
Generated text &nbsp; <code>{escape(output)}</code>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=epochs)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--prompt",default="hello")
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    if args.steps < 1 or not args.prompt.split() or any(w not in word2idx for w in args.prompt.split()):
        parser.error("Use a positive step count and words from the training corpus.")
    losses, output = train(args.steps,args.seed,args.prompt)
    print(f"Loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(output)
    if args.report:
        args.report.write_text(report(losses,args.seed,output),encoding="utf8")

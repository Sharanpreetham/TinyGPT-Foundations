"""Positional-embedding language-model baseline. Self-attention is not implemented."""
import argparse
from pathlib import Path
from urllib.request import urlretrieve
import torch
from torch import nn
from torch.nn import functional as F


class BigramLangModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, context_size=8):
        super().__init__()
        self.context_size = context_size
        self.token_embedding_table = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding_table = nn.Embedding(context_size, embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        if idx.shape[1] > self.context_size:
            raise ValueError('Input exceeds the configured context window')
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.token_embedding_table(idx) + self.position_embedding_table(positions)
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.context_size:])
            next_token = torch.multinomial(F.softmax(logits[:, -1, :], dim=-1), 1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('input.txt'))
    parser.add_argument('--download', action='store_true', help='Fetch Tiny Shakespeare if data is missing')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--sample-tokens', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.sample_tokens < 0:
        parser.error('steps must be positive; sample-tokens must be nonnegative')
    if not args.data.exists():
        if not args.download:
            parser.error('Data missing. Supply --data or explicitly use --download')
        urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt', args.data)
    text = args.data.read_text(encoding='utf-8')
    if len(text) < 100:
        parser.error('Provide at least 100 characters for separate train/validation batches')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    chars = sorted(set(text))
    stoi = {c:i for i,c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    cutoff = int(.9 * len(data))
    train, validation = data[:cutoff], data[cutoff:]
    model = BigramLangModel(len(chars))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def batch(source):
        starts = torch.randint(len(source)-model.context_size, (32,))
        return (torch.stack([source[i:i+8] for i in starts]),
                torch.stack([source[i+1:i+9] for i in starts]))

    for step in range(args.steps):
        _, loss = model(*batch(train))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % max(1,args.steps//10) == 0:
            print(f'Step {step}: train batch cross-entropy {loss.item():.4f}')
    with torch.no_grad():
        losses = [model(*batch(validation))[1].item() for _ in range(20)]
    print(f'Validation cross-entropy (20 sampled batches): {sum(losses)/len(losses):.4f}')
    output = model.generate(torch.zeros((1,1),dtype=torch.long),args.sample_tokens)
    print(''.join(chars[i] for i in output[0].tolist()))


if __name__ == '__main__':
    main()

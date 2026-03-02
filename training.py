import urllib.request
import torch



url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "input.txt")
with open('input.txt','r',encoding='utf-8') as f:
  text =f.read()
#print("length of dataset(chars): ",len(text))
chars = sorted(list(set(text)))
vocab = len(chars)
#print(''.join(chars))
#print(vocab)
sti = {s:i for i,s in enumerate(chars)}
its={i:s for i,s in enumerate(chars)}
encoder = lambda s :[sti[c] for c in s]
decoder = lambda d :''.join(its[i] for i in d)

data = torch.tensor(encoder(text),dtype=torch.long)
#print(data.shape,data.dtype)
division = int(.9*len(data))
train_data = data[:division]
validata  = data[division:]
context_glob = 8
ins = train_data[:context_glob]
outs = train_data[1:context_glob+1]
for i in range(context_glob):
  context = ins[:i+1]
  target = outs[i]
  #print(f"when input is {context} the target: {target}")
torch.manual_seed(42069)
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(42069)
batch_size = 32
context_glob = 8
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
eval_iters = 200
n_embed=32

def batch_fetch(split):
  data = train_data if split=='train' else validata
  ix = torch.randint(len(data)-context_glob,(batch_size,))
  x = torch.stack([data[i:i+context_glob] for i in ix])
  y = torch.stack([data[i+1:i+context_glob+1] for i in ix])
  return x , y
Xb,Yb = batch_fetch('train')
#print('inputs ',Xb.shape)
#print(Xb)
#print('targets ',Yb.shape)
#print(Yb)
#print("------")



for b in range(batch_size):
  for t in range(context_glob):
    context = Xb[b, :t+1]
    target = Yb[b,t]
    #print(f"when input is {context.tolist()} the target: {target}")
class BigramLangModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab,n_embed)
        self.postion_embedding_table = nn.Embedding(context_glob,n_embed)
        self.lm_head = nn.Linear(n_embed,vocab)

    def forward(self, idx,targets=None):
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.postion_embedding_table(torch.arange(T))
        x = tok_emb+pos_emb
        logits = self.lm_head(x)
        if targets is None:
            loss=None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for i in range(max_new_tokens):
            logits,loss = self(idx)

            logits = logits[:,-1,:]
            probs = F.softmax(logits,dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx,idx_next),dim=1)
        return idx
model =BigramLangModel()
logits,loss = model(Xb,Yb)
#print(logits.shape)
#print(loss)


#print(decoder(model.generate(idx = torch.zeros((1,1), dtype = torch.long),max_new_tokens=100)[0].tolist()))
optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
batch_size =32
steps = 100000
for step in range(steps):

  Xb,Yb = batch_fetch('train')
  logits,loss = model(Xb,Yb)
  optimizer.zero_grad(set_to_none=True)
  if step % 10000 == 0:
        print(f"Step {step}/{steps}: Loss {loss.item():.4f}")
  loss.backward()
  optimizer.step()
#print(loss.item())
print(decoder(model.generate(idx = torch.zeros((1,1), dtype = torch.long),max_new_tokens=300)[0].tolist()))
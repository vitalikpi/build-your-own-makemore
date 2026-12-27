"""Reference for stages 08-14: the same bigram model as a one-layer neural net."""
import torch
import torch.nn.functional as F


def build_dataset(words, stoi):
    xs, ys = [], []
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            xs.append(stoi[ch1])
            ys.append(stoi[ch2])
    return torch.tensor(xs), torch.tensor(ys)


def logits(xs, W):
    xenc = F.one_hot(xs, num_classes=W.shape[0]).float()
    return xenc @ W


def softmax(logits):
    counts = logits.exp()
    return counts / counts.sum(1, keepdims=True)


def loss(probs, ys):
    return -probs[torch.arange(ys.shape[0]), ys].log().mean()


def train(xs, ys, W, steps, lr, reg=0.0):
    W.requires_grad_()
    losses = []
    for _ in range(steps):
        # forward pass
        probs = softmax(logits(xs, W))
        l = loss(probs, ys) + reg * (W**2).mean()
        losses.append(l.item())
        # backward pass
        W.grad = None
        l.backward()
        # update
        W.data += -lr * W.grad
    return losses


def sample_nn(W, itos, g, n):
    names = []
    for _ in range(n):
        out = []
        ix = 0
        while True:
            p = softmax(logits(torch.tensor([ix]), W))
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            out.append(itos[ix])
            if ix == 0:
                break
        names.append(''.join(out))
    return names

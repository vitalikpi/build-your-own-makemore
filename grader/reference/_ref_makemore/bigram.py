"""Reference for stages 02-07: the counting bigram model, written the way the video does it."""
import torch


def bigrams(w):
    chs = ['<S>'] + list(w) + ['<E>']
    return list(zip(chs, chs[1:]))


def count_bigrams_dict(words):
    b = {}
    for w in words:
        for bigram in bigrams(w):
            b[bigram] = b.get(bigram, 0) + 1
    return b


def build_vocab(words):
    chars = sorted(list(set(''.join(words))))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi['.'] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def count_matrix(words, stoi):
    n = len(stoi)
    N = torch.zeros((n, n), dtype=torch.int32)
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            N[stoi[ch1], stoi[ch2]] += 1
    return N


def sample(N, itos, g, n):
    names = []
    for _ in range(n):
        out = []
        ix = 0
        while True:
            p = N[ix].float()
            p = p / p.sum()
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            out.append(itos[ix])
            if ix == 0:
                break
        names.append(''.join(out))
    return names


def probabilities(N, smoothing=0):
    P = (N + smoothing).float()
    P /= P.sum(1, keepdim=True)
    return P


def nll(words, P, stoi):
    log_likelihood = 0.0
    n = 0
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            prob = P[stoi[ch1], stoi[ch2]]
            log_likelihood += torch.log(prob).item()
            n += 1
    return -log_likelihood / n

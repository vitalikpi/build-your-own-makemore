"""Reference for stages 15-19: the video's exercises E01-E05."""
import random

import torch
import torch.nn.functional as F

from .bigram import count_matrix, nll, probabilities


# E01: trigram. Two '.' at the start, so the first letter is predicted from '..' and every word
# gives as many examples as the bigram model does (len(w) + 1): the losses are comparable.
def trigrams(w):
    chs = ['.', '.'] + list(w) + ['.']
    return list(zip(chs, chs[1:], chs[2:]))


def trigram_counts(words, stoi):
    n = len(stoi)
    N = torch.zeros((n, n, n), dtype=torch.int32)
    for w in words:
        for ch1, ch2, ch3 in trigrams(w):
            N[stoi[ch1], stoi[ch2], stoi[ch3]] += 1
    return N


def trigram_probabilities(N, smoothing=0):
    P = (N + smoothing).float()
    P /= P.sum(2, keepdim=True)
    return P


def trigram_nll(words, P, stoi):
    log_likelihood = 0.0
    n = 0
    for w in words:
        for ch1, ch2, ch3 in trigrams(w):
            log_likelihood += torch.log(P[stoi[ch1], stoi[ch2], stoi[ch3]]).item()
            n += 1
    return -log_likelihood / n


# E02: splits
def split(words, seed=42):
    words = list(words)
    random.Random(seed).shuffle(words)
    n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
    return words[:n1], words[n1:n2], words[n2:]


def split_losses(train, dev, test, stoi, smoothing=1):
    P2 = probabilities(count_matrix(train, stoi), smoothing)
    P3 = trigram_probabilities(trigram_counts(train, stoi), smoothing)
    return {
        'bigram': {name: nll(ws, P2, stoi) for name, ws in (('train', train), ('dev', dev), ('test', test))},
        'trigram': {name: trigram_nll(ws, P3, stoi) for name, ws in (('train', train), ('dev', dev), ('test', test))},
    }


# E03: tune the smoothing of the trigram model on dev
def tune_smoothing(train, dev, stoi, candidates):
    N = trigram_counts(train, stoi)
    dev_losses = {s: trigram_nll(dev, trigram_probabilities(N, s), stoi) for s in candidates}
    best = min(candidates, key=lambda s: dev_losses[s])
    return best, dev_losses


# E04: one_hot(xs) @ W just picks rows of W
def logits_indexed(xs, W):
    return W[xs]


# E05: F.cross_entropy fuses softmax + nll, and is numerically stable
def loss_ce(logits, ys):
    return F.cross_entropy(logits, ys)

# Stages 02-07 — the counting bigram model: bigrams, count_bigrams_dict, build_vocab, count_matrix,
# sample, probabilities, nll. Start at stages/02-bigram-dict.md
import torch

def bigrams(w):
    """The bigrams of word w with the video's special tokens, as a list of tuples:
       bigrams('emma') == [('<S>', 'e'), ('e', 'm'), ('m', 'm'), ('m', 'a'), ('a', '<E>')]"""
    w = ['<S>'] + list(w) + ['<E>']
    res = []
    for i in range(len(w)-1):
        res.append((w[i], w[i+1]))
    return res

def count_bigrams_dict(words):
    """{bigram: how often it occurs in all the words}, e.g. {('<S>', 'e'): 1531, ...}"""
    counter = {}

    for w in words:
        for b in bigrams(w):
            counter[b] = counter.get(b, 0) + 1

    return counter

def bigrams2(w):
    """The bigrams of word w with the video's special tokens, as a list of tuples:
       bigrams('emma') == [('<S>', 'e'), ('e', 'm'), ('m', 'm'), ('m', 'a'), ('a', '<E>')]"""
    w = ['.'] + list(w) + ['.']
    res = []
    for i in range(len(w)-1):
        res.append((w[i], w[i+1]))
    return res

def count_bigrams_dict2(words):
    """{bigram: how often it occurs in all the words}, e.g. {('<S>', 'e'): 1531, ...}"""
    counter = {}

    for w in words:
        for b in bigrams2(w):
            counter[b] = counter.get(b, 0) + 1

    return counter

def build_vocab(words):
    """
    (stoi, itos): '.' is 0, then the sorted characters of the words from 1.
    stoi = {'.': 0, 'a': 1, ..., 'z': 26},
    itos = {0: '.', 1: 'a', ..., 26: 'z'}
    """
    characters = sorted(list(set([c for w in words for c in w])))

    stoi = {c: i+1 for i, c in enumerate(characters) }
    stoi['.'] = 0

    itos = {i: c for c, i in stoi.items()}

    return stoi, itos

def count_matrix(words, stoi):
    """
    N, a len(stoi) x len(stoi) torch.int32 tensor: N[i, j] counts how often character j
       follows character i, with '.' before and after every word.
    """
    sz = len(stoi)
    res = torch.zeros((sz, sz), dtype=torch.int32)

    bigrams_dict = count_bigrams_dict2(words)

    for bigram, count in bigrams_dict.items():
        (c1, c2) = bigram
        row = stoi[c1]
        col = stoi[c2]
        res[row, col] = count

    return res

def sample(N, itos, g, n):
    """n names sampled from the counts N, using torch.Generator g. Each name is a string
       ending in the '.' that stopped it, like 'mor.'"""
    names = []
    for _ in range(n):
        i = 0
        name = ""
        while True:
            p = N[i, :].float()
            p /= p.sum()
            char_ind = torch.multinomial(p, 1,  replacement=True, generator=g).item()
            name += itos[char_ind]
            if itos[char_ind] == '.':
                names.append(name)
                break
            i = char_ind

    return names
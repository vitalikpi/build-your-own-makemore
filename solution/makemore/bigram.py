# Stages 02-07 — the counting bigram model: bigrams, count_bigrams_dict, build_vocab, count_matrix,
# sample, probabilities, nll. Start at stages/02-bigram-dict.md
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
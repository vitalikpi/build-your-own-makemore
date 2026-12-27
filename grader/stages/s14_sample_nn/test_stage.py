import torch

from _ref_makemore import bigram as ref_bigram
from _ref_makemore import nn as ref
from helpers import counts, fail, generator, user, vocab


def compare(sample_nn, W, what):
    _, itos = vocab()
    got = sample_nn(W.clone(), itos, generator(), 10)
    expected = ref.sample_nn(W, itos, generator(), 10)
    if not isinstance(got, list) or len(got) != 10:
        fail(f'sample_nn(..., n=10) should return a list of 10 names, got {got!r}')
    for i, (g, e) in enumerate(zip(got, expected)):
        if g != e:
            fail(f'{what}: name #{i + 1} is {g!r}, expected {e!r}\n\nall names: {got!r}\nexpected:  {expected!r}')


def test_random_W():
    sample_nn = user('makemore.nn', 'sample_nn')
    compare(sample_nn, torch.randn((27, 27), generator=generator()), 'random W')


def test_log_counts_W():
    sample_nn = user('makemore.nn', 'sample_nn')
    # W = log(P): the neural net and the counting model are the same model
    compare(sample_nn, ref_bigram.probabilities(counts(), 1).log(), 'W = log of the smoothed probabilities')


def test_deterministic_chain():
    sample_nn = user('makemore.nn', 'sample_nn')
    W = torch.full((3, 3), -20.0)
    W[0, 1] = W[1, 2] = W[2, 0] = 20.0  # . -> a -> b -> .
    got = sample_nn(W, {0: '.', 1: 'a', 2: 'b'}, generator(), 2)
    if got != ['ab.', 'ab.']:
        fail(f"with a W that only allows . -> a -> b -> ., sample_nn gave {got!r}, expected ['ab.', 'ab.']")

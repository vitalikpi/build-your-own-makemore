import pytest
import torch

from _ref_makemore import bigram as ref
from helpers import check, check_tensor, counts, fail, user, vocab, words


def test_smoothing_one():
    probabilities = user('makemore.bigram', 'probabilities')
    check_tensor(probabilities(counts().clone(), smoothing=1), ref.probabilities(counts(), 1), 'probabilities(N, smoothing=1)')
    check_tensor(probabilities(counts().clone()), ref.probabilities(counts()), 'probabilities(N) (smoothing defaults to 0)')


@pytest.mark.timeout(30)
def test_no_more_infinity():
    probabilities, nll = user('makemore.bigram', 'probabilities', 'nll')
    stoi, _ = vocab()
    P = probabilities(counts().clone(), smoothing=1)
    expected = ref.probabilities(counts(), 1)
    check(nll(['andrejq'], P, stoi), ref.nll(['andrejq'], expected, stoi), "nll(['andrejq']) with smoothing=1", rel=1e-5)
    check(nll(words(), P, stoi), ref.nll(words(), expected, stoi), 'nll on all words with smoothing=1 (about 2.4546)', rel=1e-5)


def test_lots_of_smoothing_is_uniform():
    probabilities = user('makemore.bigram', 'probabilities')
    P = probabilities(counts().clone(), smoothing=1_000_000)
    spread = (P.max(1).values - P.min(1).values).max().item()
    if spread > 1e-3:
        fail(f'with smoothing=1e6 every row should be almost uniform (1/27 each), but a row spans {spread:.4f}')


def test_counts_untouched():
    probabilities = user('makemore.bigram', 'probabilities')
    N = counts().clone()
    probabilities(N, smoothing=1)
    if not torch.equal(N, counts()):
        fail('probabilities(N, smoothing=1) changed N: add the fake counts to a copy')

import pytest
import torch

from _ref_makemore import bigram as ref_bigram
from _ref_makemore import exercises as ref
from helpers import check, check_tensor, counts, fail, user, vocab, words


def test_trigrams_of_emma():
    trigrams = user('makemore.exercises', 'trigrams')
    expected = [('.', '.', 'e'), ('.', 'e', 'm'), ('e', 'm', 'm'), ('m', 'm', 'a'), ('m', 'a', '.')]
    got = trigrams('emma')
    if list(got) != expected:
        fail(f"trigrams('emma') is {got!r}, expected {expected!r}")


@pytest.mark.timeout(30)
def test_counts():
    trigram_counts = user('makemore.exercises', 'trigram_counts')
    stoi, _ = vocab()
    N = trigram_counts(words(), stoi)
    check_tensor(N, ref.trigram_counts(words(), stoi), 'trigram_counts(words, stoi)')
    check(N[0, 0].sum().item(), 32033, "N[0, 0].sum() (every word starts after '..')")


@pytest.mark.timeout(30)
def test_probabilities():
    trigram_probabilities = user('makemore.exercises', 'trigram_probabilities')
    N = ref.trigram_counts(words(), vocab()[0])
    for s in (1, 0.1):
        P = trigram_probabilities(N.clone(), s)
        check_tensor(P, ref.trigram_probabilities(N, s), f'trigram_probabilities(N, smoothing={s})')
    check_tensor(P.sum(2), torch.ones(27, 27), 'P.sum(2) (each pair of characters gives a distribution)', atol=1e-5)


@pytest.mark.timeout(60)
def test_better_than_bigram():
    trigram_nll = user('makemore.exercises', 'trigram_nll')
    stoi, _ = vocab()
    P = ref.trigram_probabilities(ref.trigram_counts(words(), stoi), 1)
    got = trigram_nll(words(), P, stoi)
    check(got, ref.trigram_nll(words(), P, stoi), 'trigram_nll on all words, smoothing=1 (about 2.2126)', rel=1e-5)
    bigram = ref_bigram.nll(words(), ref_bigram.probabilities(counts(), 1), stoi)
    if not float(got) < bigram:
        fail(f'the trigram loss {float(got):.4f} should beat the bigram loss {bigram:.4f}')

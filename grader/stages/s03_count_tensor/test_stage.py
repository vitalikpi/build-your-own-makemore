import pytest
import torch

from _ref_makemore import bigram as ref
from helpers import check, check_tensor, fail, user, words


def test_vocab():
    build_vocab = user('makemore.bigram', 'build_vocab')
    stoi, itos = build_vocab(words())
    ref_stoi, ref_itos = ref.build_vocab(words())
    check(len(stoi), 27, 'len(stoi)')
    for s, i in (('.', 0), ('a', 1), ('b', 2), ('z', 26)):
        check(stoi.get(s), i, f'stoi[{s!r}]')
    if stoi != ref_stoi:
        fail(f'stoi is {stoi!r}, expected {ref_stoi!r}')
    if dict(itos) != ref_itos:
        fail(f'itos is {itos!r}, expected {ref_itos!r} (itos[i] is the character with index i)')


def test_vocab_of_other_words():
    build_vocab = user('makemore.bigram', 'build_vocab')
    stoi, itos = build_vocab(['cab', 'bad'])
    expected = {'.': 0, 'a': 1, 'b': 2, 'c': 3, 'd': 4}
    if stoi != expected:
        fail(f"build_vocab(['cab', 'bad']) stoi is {stoi!r}, expected {expected!r}")


@pytest.mark.timeout(30)
def test_count_matrix():
    count_matrix = user('makemore.bigram', 'count_matrix')
    stoi, _ = ref.build_vocab(words())
    N = count_matrix(words(), stoi)
    expected = ref.count_matrix(words(), stoi)
    check_tensor(N, expected, 'N')
    check(N[0, 0].item(), 0, 'N[0, 0] (an empty word: "." straight after ".")')
    check(N.sum().item(), 228146, 'N.sum() (the number of bigrams)')


def test_count_matrix_small_vocab():
    count_matrix = user('makemore.bigram', 'count_matrix')
    stoi = {'.': 0, 'a': 1, 'b': 2, 'c': 3, 'd': 4}
    N = count_matrix(['cab', 'bad'], stoi)
    check_tensor(N, ref.count_matrix(['cab', 'bad'], stoi), "count_matrix(['cab', 'bad']) with a 5-character vocab",
                 context='N should be len(stoi) x len(stoi), not always 27 x 27')
    if N.dtype != torch.int32:
        fail(f'N.dtype is {N.dtype}, expected torch.int32')

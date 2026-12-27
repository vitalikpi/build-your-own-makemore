import torch

from _ref_makemore import bigram as ref
from helpers import check_tensor, counts, fail, user


def test_probabilities():
    probabilities = user('makemore.bigram', 'probabilities')
    P = probabilities(counts().clone())
    check_tensor(P, ref.probabilities(counts()), 'P',
                 context='Each row of P should be a row of N divided by that row\'s sum. Did N.sum(1) keep its dim (keepdim=True)?')
    check_tensor(P.sum(1), torch.ones(27), 'P.sum(1) (every row is a distribution)', atol=1e-5)


def test_rows_not_columns():
    probabilities = user('makemore.bigram', 'probabilities')
    # bigram counts happen to have equal row and column sums; these don't
    N = torch.tensor([[1, 3], [0, 4]], dtype=torch.int32)
    P = probabilities(N)
    expected = torch.tensor([[0.25, 0.75], [0.0, 1.0]])
    if isinstance(P, torch.Tensor) and P.shape == (2, 2) and torch.allclose(P.float(), torch.tensor([[1.0, 3 / 7], [0.0, 4 / 7]])):
        fail('probabilities([[1, 3], [0, 4]]) normalized the columns, not the rows.\n'
             'N.sum(1) without keepdim=True has shape (2,), which broadcasts as a row (1, 2).')
    check_tensor(P, expected, 'probabilities([[1, 3], [0, 4]])')


def test_counts_untouched():
    probabilities = user('makemore.bigram', 'probabilities')
    N = counts().clone()
    probabilities(N)
    if N.dtype != torch.int32 or not torch.equal(N, counts()):
        fail('probabilities(N) changed N. Make a float copy first: N.float() returns a new tensor.')

import torch

from _ref_makemore import nn as ref
from helpers import check_tensor, fail, generator, user, vocab


def test_softmax_emma():
    softmax = user('makemore.nn', 'softmax')
    xs, _ = ref.build_dataset(['emma'], vocab()[0])
    lg = ref.logits(xs, torch.randn((27, 27), generator=generator()))
    probs = softmax(lg)
    check_tensor(probs, ref.softmax(lg), 'softmax(logits) for emma')
    check_tensor(probs.sum(1), torch.ones(5), 'softmax(logits).sum(1) (every row sums to 1)', atol=1e-5)


def test_normalizes_rows():
    softmax = user('makemore.nn', 'softmax')
    lg = torch.log(torch.tensor([[1.0, 3.0], [2.0, 2.0], [0.5, 1.5]]))
    got = softmax(lg)
    expected = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.25, 0.75]])
    if isinstance(got, torch.Tensor) and got.shape == expected.shape and torch.allclose(got.sum(0), torch.ones(2)):
        fail('softmax normalized the columns: sum over dim 1 with keepdim=True')
    check_tensor(got, expected, 'softmax(log([[1, 3], [2, 2], [0.5, 1.5]]))')


def test_differentiable():
    softmax = user('makemore.nn', 'softmax')
    lg = torch.randn((4, 6), generator=generator(), requires_grad=True)
    weights = torch.arange(6.0)
    (softmax(lg) * weights).sum().backward()
    lr = lg.detach().clone().requires_grad_()
    (ref.softmax(lr) * weights).sum().backward()
    check_tensor(lg.grad, lr.grad, 'gradient through softmax')

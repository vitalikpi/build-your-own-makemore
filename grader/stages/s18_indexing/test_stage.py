import pytest
import torch
import torch.nn.functional as F

from _ref_makemore import nn as ref
from helpers import check_tensor, generator, user, vocab, words


@pytest.fixture
def no_one_hot(monkeypatch):
    def banned(*args, **kwargs):
        raise AssertionError('F.one_hot is off limits in this stage: index into W instead')
    monkeypatch.setattr(F, 'one_hot', banned)
    monkeypatch.setattr(torch.nn.functional, 'one_hot', banned)


def test_same_logits(no_one_hot):
    logits_indexed = user('makemore.exercises', 'logits_indexed')
    xs, _ = ref.build_dataset(words(), vocab()[0])
    W = torch.randn((27, 27), generator=generator())
    with torch.no_grad():
        expected = W[xs]  # the same as F.one_hot(xs, 27).float() @ W
    check_tensor(logits_indexed(xs, W), expected, 'logits_indexed(xs, W) (should equal one_hot(xs) @ W)')


def test_same_gradient(no_one_hot):
    logits_indexed = user('makemore.exercises', 'logits_indexed')
    xs, ys = ref.build_dataset(['emma', 'olivia', 'ava'], vocab()[0])
    W = torch.randn((27, 27), generator=generator(), requires_grad=True)
    ref.loss(ref.softmax(logits_indexed(xs, W)), ys).backward()
    Wr = W.detach().clone().requires_grad_()
    ref.loss(ref.softmax(Wr[xs]), ys).backward()
    check_tensor(W.grad, Wr.grad, 'W.grad through logits_indexed')

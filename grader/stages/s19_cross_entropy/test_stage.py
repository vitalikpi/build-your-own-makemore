import math

import torch

from _ref_makemore import nn as ref
from helpers import check, check_tensor, fail, generator, user, vocab, words


def test_same_loss():
    loss_ce = user('makemore.exercises', 'loss_ce')
    for wds, what in ((['emma'], 'emma'), (words(), 'all words')):
        xs, ys = ref.build_dataset(wds, vocab()[0])
        lg = ref.logits(xs, torch.randn((27, 27), generator=generator()))
        check(float(loss_ce(lg, ys)), ref.loss(ref.softmax(lg), ys).item(), f'loss_ce on {what}', rel=1e-5)


def test_same_gradient():
    loss_ce = user('makemore.exercises', 'loss_ce')
    xs, ys = ref.build_dataset(['emma', 'olivia', 'ava'], vocab()[0])
    W = torch.randn((27, 27), generator=generator(), requires_grad=True)
    loss_ce(ref.logits(xs, W), ys).backward()
    Wr = W.detach().clone().requires_grad_()
    ref.loss(ref.softmax(ref.logits(xs, Wr)), ys).backward()
    check_tensor(W.grad, Wr.grad, 'W.grad through loss_ce', rtol=1e-4, atol=1e-6)


def test_large_logits():
    loss_ce = user('makemore.exercises', 'loss_ce')
    lg = torch.tensor([[1000.0, 0.0, -1000.0], [5.0, 1000.0, 0.0]])
    ys = torch.tensor([0, 2])
    manual = ref.loss(ref.softmax(lg), ys).item()  # exp(1000) overflows: nan
    got = float(loss_ce(lg, ys))
    if not math.isfinite(got):
        fail(f'loss_ce on logits of ±1000 is {got} (the exp/normalize version gives {manual}). '
             'F.cross_entropy subtracts the max logit first, so it never overflows.')
    check(got, 500.0, 'loss_ce on logits of ±1000', rel=1e-5)

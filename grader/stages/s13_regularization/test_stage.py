import pytest
import torch

from _ref_makemore import nn as ref
from helpers import check, check_tensor, fail, generator, user, vocab, words


def run(train, xs, ys, steps, lr, reg):
    W = torch.randn((27, 27), generator=generator())
    return train(xs, ys, W, steps, lr, reg=reg), W


@pytest.mark.timeout(60)
def test_matches_reference():
    train = user('makemore.nn', 'train')
    xs, ys = ref.build_dataset(words(), vocab()[0])
    for reg in (0.01, 1.0):
        losses, W = run(train, xs, ys, 20, 50, reg)
        exp_losses, exp_W = run(ref.train, xs, ys, 20, 50, reg)
        for k, (g, e) in enumerate(zip(losses, exp_losses)):
            check(g, e, f'reg={reg}: loss #{k + 1} (the data loss plus reg * (W**2).mean())', rel=1e-4)
        check_tensor(W, exp_W, f'reg={reg}: W after 20 steps', rtol=1e-3, atol=1e-4)


@pytest.mark.timeout(60)
def test_stronger_regularization_is_smoother():
    train = user('makemore.nn', 'train')
    xs, ys = ref.build_dataset(words()[:2000], vocab()[0])

    def entropy(reg):
        _, W = run(train, xs, ys, 50, 10, reg)
        p = ref.softmax(W.detach())
        return -(p * p.log()).sum(1).mean().item()

    weak, strong = entropy(0.0), entropy(5.0)
    if not strong > weak:
        fail(f'with reg=5 the predictions should be flatter (higher entropy) than with reg=0, '
             f'got {strong:.4f} vs {weak:.4f}')


def test_reg_defaults_to_zero():
    train = user('makemore.nn', 'train')
    xs, ys = ref.build_dataset(['emma'], vocab()[0])
    a, _ = run(train, xs, ys, 3, 0.1, 0.0)
    W = torch.randn((27, 27), generator=generator())
    b = train(xs, ys, W, 3, 0.1)
    for k, (x, y) in enumerate(zip(a, b)):
        check(y, x, f'train without reg, loss #{k + 1} (same as reg=0)', rel=1e-6)

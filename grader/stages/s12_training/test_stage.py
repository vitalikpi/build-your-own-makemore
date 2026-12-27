import pytest
import torch

from _ref_makemore import nn as ref
from helpers import check, check_tensor, fail, generator, user, vocab, words


def run(train, wds, steps, lr, **kw):
    xs, ys = ref.build_dataset(wds, vocab()[0])
    W = torch.randn((27, 27), generator=generator())  # no requires_grad: train turns it on
    losses = train(xs, ys, W, steps, lr, **kw)
    return losses, W


def compare(train, wds, steps, lr, what, **kw):
    losses, W = run(train, wds, steps, lr, **kw)
    exp_losses, exp_W = run(ref.train, wds, steps, lr, **kw)
    if not isinstance(losses, list) or len(losses) != steps:
        fail(f'train(..., steps={steps}) should return a list of {steps} losses, got {losses!r}')
    for k, (g, e) in enumerate(zip(losses, exp_losses)):
        check(g, e, f'{what}: loss #{k + 1}' + (' (zeroed the grads? stepped against the gradient?)' if k else ''),
              rel=1e-4)
    check_tensor(W, exp_W, f'{what}: W after {steps} steps (update W in place)', rtol=1e-3, atol=1e-4)
    return losses


def test_emma():
    train = user('makemore.nn', 'train')
    losses = compare(train, ['emma'], 3, 0.1, "['emma'], lr=0.1")
    check(round(losses[0], 2), 3.77, 'first loss on emma (3.77 in the video)')


@pytest.mark.timeout(60)
def test_whole_dataset():
    train = user('makemore.nn', 'train')
    losses = compare(train, words(), 20, 50, 'all words, lr=50')
    if not losses[-1] < losses[0]:
        fail(f'the loss went from {losses[0]:.4f} to {losses[-1]:.4f}; it should go down')

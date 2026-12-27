import torch

from _ref_makemore import nn as ref
from helpers import check, check_tensor, fail, generator, user, vocab, words


def forward(xs, W):
    return ref.softmax(ref.logits(xs, W))


def test_emma():
    loss = user('makemore.nn', 'loss')
    xs, ys = ref.build_dataset(['emma'], vocab()[0])
    W = torch.randn((27, 27), generator=generator())
    got = loss(forward(xs, W), ys)
    if not isinstance(got, torch.Tensor) or got.dim() != 0:
        fail(f'loss should return a 0-dimensional tensor (so you can call .backward() on it), got {got!r}')
    check(got.item(), ref.loss(forward(xs, W), ys).item(), 'loss for emma (3.7693 in the video)', rel=1e-5)


def test_whole_dataset():
    loss = user('makemore.nn', 'loss')
    xs, ys = ref.build_dataset(words(), vocab()[0])
    W = torch.randn((27, 27), generator=generator())
    check(float(loss(forward(xs, W), ys)), ref.loss(forward(xs, W), ys).item(), 'loss over all 228146 examples', rel=1e-5)


def test_gradient():
    loss = user('makemore.nn', 'loss')
    xs, ys = ref.build_dataset(['emma', 'olivia', 'ava'], vocab()[0])
    W = torch.randn((27, 27), generator=generator(), requires_grad=True)
    loss(forward(xs, W), ys).backward()
    Wr = W.detach().clone().requires_grad_()
    ref.loss(forward(xs, Wr), ys).backward()
    if W.grad is None:
        fail('loss(...).backward() did not reach W: keep everything in torch (no .item() or Python loops)')
    check_tensor(W.grad, Wr.grad, 'W.grad after loss(...).backward()')

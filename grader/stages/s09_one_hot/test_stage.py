import torch

from _ref_makemore import nn as ref
from helpers import check_tensor, generator, user, vocab


def emma():
    return ref.build_dataset(['emma'], vocab()[0])


def test_logits_for_emma():
    logits = user('makemore.nn', 'logits')
    xs, _ = emma()
    W = torch.randn((27, 27), generator=generator())
    got = logits(xs, W)
    check_tensor(got, ref.logits(xs, W), 'logits(xs, W) for emma',
                 context='Encode xs with F.one_hot(xs, num_classes=27), cast it with .float(), then xenc @ W.')


def test_single_neuron_shape():
    logits = user('makemore.nn', 'logits')
    xs, _ = emma()
    W = torch.randn((27, 1), generator=generator())
    check_tensor(logits(xs, W), ref.logits(xs, W), 'logits(xs, W) with W of shape (27, 1): one neuron')


def test_gradient_flows():
    logits = user('makemore.nn', 'logits')
    xs, _ = emma()
    W = torch.randn((27, 27), generator=generator(), requires_grad=True)
    logits(xs, W).sum().backward()
    Wr = W.detach().clone().requires_grad_()
    ref.logits(xs, Wr).sum().backward()
    check_tensor(W.grad, Wr.grad, 'W.grad after logits(xs, W).sum().backward()')

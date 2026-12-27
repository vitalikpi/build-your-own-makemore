import torch

from _ref_makemore import nn as ref
from helpers import check, check_tensor, fail, user, vocab, words


def test_emma():
    build_dataset = user('makemore.nn', 'build_dataset')
    stoi, _ = vocab()
    xs, ys = build_dataset(['emma'], stoi)
    for name, got, exp in (('xs', xs, [0, 5, 13, 13, 1]), ('ys', ys, [5, 13, 13, 1, 0])):
        if not isinstance(got, torch.Tensor):
            fail(f'{name} should be a torch.Tensor, got {type(got).__name__}')
        if got.dtype != torch.int64:
            fail(f'{name}.dtype is {got.dtype}, expected torch.int64. torch.Tensor(...) always makes '
                 'float32; torch.tensor(...) keeps the integer type.')
        check_tensor(got, torch.tensor(exp), f"{name} for ['emma']")


def test_whole_dataset():
    build_dataset = user('makemore.nn', 'build_dataset')
    stoi, _ = vocab()
    xs, ys = build_dataset(words(), stoi)
    exs, eys = ref.build_dataset(words(), stoi)
    check(xs.nelement(), 228146, 'number of examples')
    check_tensor(xs, exs, 'xs')
    check_tensor(ys, eys, 'ys')

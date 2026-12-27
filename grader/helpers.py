"""Shared test helpers: importing the user's code, float and tensor checks, the dataset."""
import functools
import importlib
import math
from pathlib import Path

import pytest
import torch

from _ref_makemore import bigram as ref_bigram
from _ref_makemore import data as ref_data

NAMES = Path(__file__).resolve().parent.parent / 'names.txt'
SEED = 2147483647  # the video's seed
REL, ABS = 1e-6, 1e-9


def fail(msg):
    pytest.fail(msg, pytrace=False)


def user(modname, *names):
    """Import names from the user's solution, failing the test with a readable message."""
    try:
        mod = importlib.import_module(modname)
    except ImportError as e:
        fail(f'could not import {modname} from solution/: {e}')
    missing = [n for n in names if not hasattr(mod, n)]
    if missing:
        fail(f'{modname} has no {", ".join(missing)} yet (solution/{modname.replace(".", "/")}.py)')
    vals = [getattr(mod, n) for n in names]
    return vals[0] if len(vals) == 1 else vals


def close(got, expected, rel=REL, abs_=ABS):
    try:
        got = float(got)
    except (TypeError, ValueError, RuntimeError):
        return False
    if math.isinf(expected) or math.isnan(expected):
        return got == expected or (math.isnan(got) and math.isnan(expected))
    return math.isclose(got, expected, rel_tol=rel, abs_tol=abs_)


def check(got, expected, what, context='', rel=REL, abs_=ABS):
    if close(got, expected, rel, abs_):
        return
    fail(f'{what}: got {got!r}, expected {expected!r}' + (f'\n\n{context}' if context else ''))


def check_tensor(got, expected, what, rtol=1e-5, atol=1e-6, dtype=True, context=''):
    """Same type, shape, dtype (optional) and values; on a mismatch, show the worst entry."""
    ctx = f'\n\n{context}' if context else ''
    if not isinstance(got, torch.Tensor):
        fail(f'{what}: expected a torch.Tensor, got {type(got).__name__}{ctx}')
    if got.shape != expected.shape:
        fail(f'{what}: shape is {tuple(got.shape)}, expected {tuple(expected.shape)}{ctx}')
    if dtype and got.dtype != expected.dtype:
        fail(f'{what}: dtype is {got.dtype}, expected {expected.dtype}{ctx}')
    g, e = got.detach().double(), expected.detach().double()
    if torch.allclose(g, e, rtol=rtol, atol=atol, equal_nan=True):
        return
    diff = (g - e).abs().nan_to_num(nan=float('inf'))
    idx = tuple(int(i) for i in torch.unravel_index(diff.argmax(), diff.shape))
    at = f'[{", ".join(map(str, idx))}]' if idx else ''
    fail(f'{what}{at}: got {g[idx].item():.6g}, expected {e[idx].item():.6g} '
         f'({int((diff > atol + rtol * e.abs()).sum())} of {e.numel()} entries differ){ctx}')


def generator():
    """A fresh torch.Generator seeded like the video, so you and the reference draw the same numbers."""
    return torch.Generator().manual_seed(SEED)


@functools.lru_cache
def words():
    return ref_data.load_words(NAMES)


@functools.lru_cache
def vocab():
    return ref_bigram.build_vocab(words())


@functools.lru_cache
def counts():
    return ref_bigram.count_matrix(words(), vocab()[0])

import torch

from _ref_makemore import bigram as ref
from helpers import counts, fail, generator, user, vocab


def test_matches_reference():
    sample = user('makemore.bigram', 'sample')
    _, itos = vocab()
    got = sample(counts().clone(), itos, generator(), 20)
    expected = ref.sample(counts(), itos, generator(), 20)
    if not isinstance(got, list) or len(got) != 20:
        fail(f'sample(..., n=20) should return a list of 20 names, got {got!r}')
    for i, (g, e) in enumerate(zip(got, expected)):
        if g != e:
            fail(f'name #{i + 1} is {g!r}, expected {e!r}\n\nall names: {got!r}\nexpected:  {expected!r}\n\n'
                 'Draw exactly one sample per character, with torch.multinomial(p, num_samples=1, '
                 'replacement=True, generator=g), starting at index 0 and stopping after you draw 0.')


def test_names_end_with_dot():
    sample = user('makemore.bigram', 'sample')
    _, itos = vocab()
    for name in sample(counts().clone(), itos, generator(), 10):
        if not name.endswith('.') or '.' in name[:-1]:
            fail(f'{name!r}: every name ends with the "." that stopped it, and has no other "."')


def test_deterministic_chain():
    sample = user('makemore.bigram', 'sample')
    # . -> a -> b -> . always
    N = torch.tensor([[0, 5, 0], [0, 0, 7], [3, 0, 0]], dtype=torch.int32)
    got = sample(N, {0: '.', 1: 'a', 2: 'b'}, generator(), 3)
    if got != ['ab.', 'ab.', 'ab.']:
        fail(f"with counts that only allow . -> a -> b -> ., sample gave {got!r}, expected ['ab.', 'ab.', 'ab.']")

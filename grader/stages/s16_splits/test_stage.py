from collections import Counter

import pytest

from _ref_makemore import exercises as ref
from helpers import check, fail, user, vocab, words


def test_split():
    split = user('makemore.exercises', 'split')
    ws = list(words())
    tr, dv, te = split(ws)
    if ws != list(words()):
        fail('split(words) shuffled the list you passed in: shuffle a copy')
    check(len(tr), 25626, 'len(train)')
    check(len(dv), 3203, 'len(dev)')
    check(len(te), 3204, 'len(test)')
    etr, edv, ete = ref.split(ws)
    for name, g, e in (('train', tr, etr), ('dev', dv, edv), ('test', te, ete)):
        if list(g) != e:
            fail(f'{name} starts {list(g)[:5]!r}, expected {e[:5]!r}.\n'
                 'Shuffle a copy with random.Random(seed).shuffle(...) (the same as random.seed(42); random.shuffle(...)), '
                 'then cut at int(0.8 * n) and int(0.9 * n).')
    if Counter(tr) + Counter(dv) + Counter(te) != Counter(ws):
        fail('train + dev + test should be exactly the original words')


def test_seed():
    split = user('makemore.exercises', 'split')
    a, b = split(words(), seed=1)[0], ref.split(words(), seed=1)[0]
    if list(a) != b:
        fail('split(words, seed=1) gave a different train set than expected: use the seed argument')


@pytest.mark.timeout(90)
def test_losses():
    split_losses = user('makemore.exercises', 'split_losses')
    stoi, _ = vocab()
    tr, dv, te = ref.split(words())
    got = split_losses(tr, dv, te, stoi)
    expected = ref.split_losses(tr, dv, te, stoi)
    for model in ('bigram', 'trigram'):
        for part in ('train', 'dev', 'test'):
            try:
                value = got[model][part]
            except (KeyError, TypeError):
                fail(f'split_losses(...) should return {{"bigram": {{"train", "dev", "test"}}, "trigram": {{...}}}}, got {got!r}')
            check(value, expected[model][part], f'{model} loss on {part} (trained on train, smoothing=1)', rel=1e-5)

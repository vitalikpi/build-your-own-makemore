import pytest

from _ref_makemore import exercises as ref
from helpers import check, fail, user, vocab, words

CANDIDATES = [0.01, 0.1, 0.5, 1, 2, 5, 10]


@pytest.mark.timeout(90)
def test_tune():
    tune_smoothing = user('makemore.exercises', 'tune_smoothing')
    stoi, _ = vocab()
    tr, dv, _ = ref.split(words())
    best, dev_losses = tune_smoothing(tr, dv, stoi, CANDIDATES)
    exp_best, exp_losses = ref.tune_smoothing(tr, dv, stoi, CANDIDATES)
    for s in CANDIDATES:
        if s not in dev_losses:
            fail(f'dev_losses has no entry for smoothing={s}')
        check(dev_losses[s], exp_losses[s], f'dev loss of the trigram model with smoothing={s}', rel=1e-5)
    check(best, exp_best, 'best smoothing (the lowest dev loss)')


@pytest.mark.timeout(60)
def test_other_candidates():
    tune_smoothing = user('makemore.exercises', 'tune_smoothing')
    stoi, _ = vocab()
    tr, dv, _ = ref.split(words())
    best, _ = tune_smoothing(tr, dv, stoi, [3, 20])
    check(best, 3, 'best of [3, 20]')

import math

import pytest

from _ref_makemore import bigram as ref
from helpers import check, counts, fail, user, vocab, words


def P():
    return ref.probabilities(counts())


def test_first_three_words():
    nll = user('makemore.bigram', 'nll')
    stoi, _ = vocab()
    check(nll(['emma', 'olivia', 'ava'], P(), stoi), ref.nll(['emma', 'olivia', 'ava'], P(), stoi),
          'nll(["emma", "olivia", "ava"]) (the average over all 15 bigrams)', rel=1e-5)


@pytest.mark.timeout(30)
def test_whole_dataset():
    nll = user('makemore.bigram', 'nll')
    stoi, _ = vocab()
    check(nll(words(), P(), stoi), ref.nll(words(), P(), stoi), 'nll on all 32033 words (about 2.454)', rel=1e-5)


def test_impossible_bigram():
    nll = user('makemore.bigram', 'nll')
    stoi, _ = vocab()
    check(nll(['andrej'], P(), stoi), ref.nll(['andrej'], P(), stoi), "nll(['andrej'])", rel=1e-5)
    got = float(nll(['andrejq'], P(), stoi))
    if not (math.isinf(got) and got > 0):
        fail(f"nll(['andrejq']) is {got!r}, expected inf: 'jq' never occurs, so its probability is 0")

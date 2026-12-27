from _ref_makemore import bigram as ref
from helpers import check, fail, user, words


def test_bigrams_of_emma():
    bigrams = user('makemore.bigram', 'bigrams')
    expected = [('<S>', 'e'), ('e', 'm'), ('m', 'm'), ('m', 'a'), ('a', '<E>')]
    got = bigrams('emma')
    if list(got) != expected:
        fail(f"bigrams('emma') is {got!r}, expected {expected!r}")


def test_first_three_words():
    count_bigrams_dict = user('makemore.bigram', 'count_bigrams_dict')
    got = count_bigrams_dict(['emma', 'olivia', 'ava'])
    check(got.get(('a', '<E>')), 3, "count of ('a', '<E>') in emma, olivia, ava")
    if got != ref.count_bigrams_dict(['emma', 'olivia', 'ava']):
        fail(f'count_bigrams_dict(["emma", "olivia", "ava"]) is {got!r}')


def test_whole_dataset():
    count_bigrams_dict = user('makemore.bigram', 'count_bigrams_dict')
    got = count_bigrams_dict(words())
    expected = ref.count_bigrams_dict(words())
    check(len(got), len(expected), 'number of distinct bigrams')
    top = max(got.items(), key=lambda kv: kv[1])
    if top != (('n', '<E>'), 6763):
        fail(f"most common bigram is {top!r}, expected (('n', '<E>'), 6763)")
    for k, v in expected.items():
        check(got.get(k), v, f'count of {k!r}')

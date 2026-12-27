"""Reference for stage 01."""


def load_words(path):
    return open(path, 'r').read().splitlines()

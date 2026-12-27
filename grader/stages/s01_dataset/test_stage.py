from helpers import NAMES, check, fail, user


def test_names_txt():
    load_words = user('makemore.data', 'load_words')
    words = load_words(NAMES)
    if not isinstance(words, list):
        fail(f'load_words should return a list, got {type(words).__name__}')
    check(len(words), 32033, 'len(words)')
    if words[:3] != ['emma', 'olivia', 'ava']:
        fail(f"words[:3] is {words[:3]!r}, expected ['emma', 'olivia', 'ava']")
    check(min(len(w) for w in words), 2, 'shortest word length')
    check(max(len(w) for w in words), 15, 'longest word length')


def test_no_newlines_or_empty_words(tmp_path):
    load_words = user('makemore.data', 'load_words')
    for text in ('a\nbb\nccc', 'a\nbb\nccc\n'):
        path = tmp_path / 'words.txt'
        path.write_text(text)
        got = load_words(path)
        if got != ['a', 'bb', 'ccc']:
            fail(f"load_words on a file containing {text!r} gave {got!r}, expected ['a', 'bb', 'ccc']")

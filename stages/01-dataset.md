# Stage 01: Reading the dataset

**Watch:** 0:00 – 6:24 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=0s
(intro, reading and exploring the dataset)

## Task

In `solution/makemore/data.py` implement:

```python
def load_words(path):
    """Every line of the file as a list of strings, without newlines: ['emma', 'olivia', ...]"""
```

`names.txt` (32,033 names) is in the repo root. Do it as in the video: read the whole file
into one string, then `.splitlines()`.

## Checks
- `load_words('names.txt')`: 32033 words, starting `emma`, `olivia`, `ava`; shortest 2, longest 15
- a file with and without a trailing newline gives no empty word and no `\n`

## Why
Every name is a handful of training examples packed together: `isabella` says `i` is a likely
first letter, `s` is likely after `i`, … and that the name is likely to end after `a`. A
character-level language model learns all of that from this one list of strings.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 4:40
reveal: 5:21
q: How many "what comes next" examples are packed into the name isabella (8 letters)?
- 9 (correct)
- 8
- 1
why: Each of the 8 letters is predicted from what came before it, and one more says the name ends after the final a.
```

```quiz
at: 5:50
reveal: 6:02
q: A bigram language model predicts the next character from…
- Only the one character before it (correct)
- The whole word so far
- The previous two characters
why: It always works with just two characters at a time, so it's simple and weak, but a good place to start.
```

# Stage 03: Counting into a 2D tensor, with one `.` token

**Watch:** 12:45 – 24:02 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=765s
(counting bigrams in a 2D torch tensor, visualizing it, replacing <S> and <E> with a single . token)

## Task

In `solution/makemore/bigram.py` add:

```python
def build_vocab(words):
    """(stoi, itos): '.' is 0, then the sorted characters of the words from 1.
       stoi = {'.': 0, 'a': 1, ..., 'z': 26}, itos = {0: '.', 1: 'a', ..., 26: 'z'}"""

def count_matrix(words, stoi):
    """N, a len(stoi) x len(stoi) torch.int32 tensor: N[i, j] counts how often character j
       follows character i, with '.' before and after every word."""
```

This is where the video drops `<S>`/`<E>` for a single `.`. Build the vocabulary from the words
you're given (not a hard-coded alphabet), and size `N` from `stoi`.

Want the picture from the video? With matplotlib installed:
`plt.imshow(N)`, or Karpathy's annotated version with `plt.text` for every cell.

## Checks
- `stoi` and `itos` for the dataset, and for `['cab', 'bad']`
- `N` equals the reference exactly: dtype `int32`, `N[0, 0] == 0`, `N.sum() == 228146`
- a 5-character vocabulary gives a 5×5 `N`

## Why
A 2D array is much more convenient than a dict: row `i` holds everything the model knows
about what follows character `i`. With one `.` token there's no wasted row or column, and
row 0 now says how names start.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 13:51
reveal: 13:59
q: torch.zeros((3, 5)) creates a tensor of what dtype?
- float32 (correct)
- int32
- int64
why: Floats are the default. Counts are integers, so the video passes dtype=torch.int32.
```

```quiz
at: 20:54
reveal: 21:12
q: Look at the 28×28 array with <S> and <E>. What's wasteful about it?
- A whole row and a whole column can never be anything but zero (correct)
- Nothing, every cell is used
- It should be 26×26
why: <E> never comes first in a bigram and <S> never comes second, so their row and column are always zero.
```

```quiz
at: 23:30
reveal: 23:38
q: With . at index 0, what does row 0 of N count?
- How often each letter starts a name (correct)
- How often each letter ends a name
- Nothing; it's all zeros
why: Row 0 is "what follows ." and . stands before every name. Column 0 counts the endings.
```

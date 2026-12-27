# Stage 05: Broadcasting: normalize the rows

**Watch:** 36:17 – 50:14 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=2177s
(efficiency! vectorized normalization of the rows, tensor broadcasting)

## Task

In `solution/makemore/bigram.py` add:

```python
def probabilities(N):
    """P: a float copy of N with every row divided by its sum.
       P[i] is the distribution of the character after i. Don't change N."""
```

No loops: one `.sum(...)` and one division, as in the video. Read the
[broadcasting semantics](https://pytorch.org/docs/stable/notes/broadcasting.html) first.

## Checks
- `P` equals the reference, and every row sums to 1
- `N = [[1, 3], [0, 4]]` gives `[[0.25, 0.75], [0, 1]]`. Normalizing the columns by mistake
  gives something else, which the bigram counts can't detect: for them every row sum equals the
  matching column sum.
- `N` itself is unchanged (still `int32`)

## Why
Normalizing once up front is faster than renormalizing a row for every sampled character.
More importantly, broadcasting is everywhere from here on, and its bugs are silent: the
wrong version runs, returns numbers of the right shape, and is wrong.

## Broadcasting, step by step
`P` is 27×27. `P.sum(1, keepdim=True)` is 27×1, a column. Align the shapes on the right: 27 vs 1
broadcasts (the 1 is copied 27 times), and 27 vs 27 matches. Each row gets divided by its own sum.

`P.sum(1)` without `keepdim` is just `(27,)`. Aligned on the right, that becomes `(1, 27)`: a row.
The row gets copied down, so every *column* is divided by one number. It's the same sums, in
the wrong direction.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 38:10
reveal: 38:19
q: P is 27×27. What does P.sum() with no arguments return?
- One number: the sum of every entry (correct)
- The 27 row sums
- The 27 column sums
why: To sum along one dimension, pass it: P.sum(1) sums each row.
```

```quiz
at: 41:55
reveal: 43:08
q: Can you divide a 27×27 tensor by a 27×1 tensor?
- Yes: the 27×1 column is stretched across all 27 columns (correct)
- No, the shapes must be equal
- Only with torch.div
why: Right to left: 27 vs 1 broadcasts, 27 vs 27 is equal. So the division is allowed.
```

```quiz
at: 47:09
reveal: 47:26
q: Without keepdim=True the division still runs, but the result is wrong. Why?
- The 27-vector becomes a 1×27 row, so it normalizes the columns (correct)
- The sums come out different
- Broadcasting fails silently and returns P unchanged
why: A missing dimension is added on the left. (27,) → (1, 27), which is copied down instead of across.
```

```quiz
at: 49:44
reveal: 49:56
q: Why does the video change P = P / ... to P /= ...?
- In place: it doesn't allocate a new tensor (correct)
- It gives a different result
- /= also normalizes the columns
why: In-place operations reuse the memory, which can be faster.
```

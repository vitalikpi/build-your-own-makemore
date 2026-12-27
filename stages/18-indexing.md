# Stage 18: E04: Index instead of one-hot

**Watch:** 1:47:49 – 1:50:18 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=6469s
(recap: one-hot encoding really just selects a row of W)

## Task

The video's exercise E04. In `solution/makemore/exercises.py` add:

```python
def logits_indexed(xs, W):
    """The same logits as stage 09's logits(xs, W), without F.one_hot."""
```

## Checks
- the logits for the whole dataset equal `one_hot(xs) @ W` (the tests replace `F.one_hot` with a function that raises)
- gradients through it match the one-hot version

## Why
Multiplying a one-hot vector by `W` picks one row of `W`. Building a 228,146×27 matrix of
mostly zeros and multiplying it is a wasteful way to do a lookup. Indexing does the lookup
directly, and PyTorch backpropagates through it just the same. This lookup table is what
`nn.Embedding` is, and you'll meet it in the next video.

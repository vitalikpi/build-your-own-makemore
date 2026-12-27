# Stage 19: E05: F.cross_entropy

**Watch:** 1:35:49 – 1:38:36 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=5749s
(recap: the vectorized loss)

## Task

The video's exercise E05. In `solution/makemore/exercises.py` add:

```python
def loss_ce(logits, ys):
    """The same loss as stage 11's loss(softmax(logits), ys), computed with F.cross_entropy."""
```

Note that it takes the **logits**, not the probabilities.

## Checks
- the same loss as `loss(softmax(logits), ys)` on emma and on all words
- the same gradient
- logits of ±1000: the exp-and-normalize version gives `nan`; `loss_ce` gives 500

## Why
Why prefer `F.cross_entropy`? It fuses softmax and the negative log likelihood into one
operation, so it's faster, uses less memory (no `counts` and `probs` tensors), and has a
simpler backward pass. It's also numerically stable. Subtracting a constant from a row of logits
doesn't change its softmax, so PyTorch subtracts the row's max first, and `exp` never overflows.
`exp(1000)` is `inf` in float32.

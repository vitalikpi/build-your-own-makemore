# Stage 10: Softmax: from logits to probabilities

**Watch:** 1:18:46 – 1:26:17 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=4726s
(transforming neural net outputs into probabilities: the softmax)

## Task

In `solution/makemore/nn.py` add:

```python
def softmax(logits):
    """Treat each row of logits as log-counts: exponentiate to get counts, then divide every
       row by its sum, so each row is a probability distribution."""
```

Write it out as in the video: `counts = logits.exp()`, then normalize the rows. That's stage 05's
broadcasting again. Don't use `F.softmax` here.

## Checks
- `softmax` for emma's logits matches the reference, and every row sums to 1
- `log([[1, 3], [2, 2], [0.5, 1.5]])` gives `[[0.25, 0.75], [0.5, 0.5], [0.25, 0.75]]` (rows, not columns)
- gradients through it match the reference

## Why
The net outputs any real numbers, positive or negative. Probabilities must be positive and
sum to 1. Reading the outputs as *log-counts* (logits) makes it work: `exp` makes them positive
counts, and normalizing turns counts into probabilities, exactly as in part 1. Every step is
differentiable, so the loss can be backpropagated to `W`.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:20:12
reveal: 1:20:36
q: Why can't the net just output the probabilities (or counts) directly?
- Its outputs are any real numbers, including negative ones (correct)
- Probabilities can't be differentiated
- It would need 729 outputs
why: Probabilities are positive and sum to 1, and counts are positive integers. A linear layer gives neither.
```

```quiz
at: 1:21:08
reveal: 1:21:17
q: What is e^x for a negative x?
- Between 0 and 1 (correct)
- Negative
- Exactly 0
why: exp maps the whole real line onto positive numbers: negatives go below 1, positives above.
```

```quiz
at: 1:24:11
reveal: 1:24:19
q: After normalizing, what does each row of probs sum to?
- 1 (correct)
- 27
- It depends on W
why: Each row is the net's probability distribution for the character after that example's input.
```

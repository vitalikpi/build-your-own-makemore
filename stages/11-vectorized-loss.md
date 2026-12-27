# Stage 11: The vectorized loss

**Watch:** 1:26:17 – 1:38:36 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=5177s
(summary, preview to next steps, reference to micrograd, vectorized loss)

## Task

In `solution/makemore/nn.py` add:

```python
def loss(probs, ys):
    """The average negative log likelihood of the correct labels, as a 0-dimensional tensor:
       for each row i take probs[i, ys[i]], then -log, then mean."""
```

No Python loop: index with `probs[torch.arange(n), ys]`. Keep everything as tensor operations
(no `.item()`) so the loss can be backpropagated.

## Checks
- emma with the video's seeded `W` (`torch.randn((27, 27), generator=g)`): **3.7693**
- the loss over all 228,146 examples
- `loss(...).backward()` gives `W` the same gradient as the reference

## Why
This is stage 06's loss, but over the net's predictions and in one vectorized expression.
It's the same recipe as micrograd's training (forward pass, one loss number, backward), with
the negative log likelihood instead of squared error, because this is classification.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:30:08
reveal: 1:30:24
q: The untrained net gives e (the correct next character after .) a 1% probability. How good is that?
- Bad: a uniform guess would give about 4% (correct)
- Good: it's above zero
- Perfect, since it's a training example
why: A random W is worse than knowing nothing, and that's what the high loss of 3.77 says.
```

```quiz
at: 1:32:22
reveal: 1:32:31
q: Re-seeding W until the loss happens to be low: is that a good way to train?
- No, use the gradient of the loss with respect to W (correct)
- Yes, with enough tries
- Yes, it's how PyTorch does it
why: "That is amateur hour." The loss is differentiable, so gradients tell you how to change every weight.
```

```quiz
at: 1:35:49
reveal: 1:35:56
q: Micrograd used squared error. Why not here?
- This is classification, so the loss is the negative log likelihood (correct)
- Squared error can't be backpropagated
- Squared error would be too slow
why: The outputs are probabilities over 27 classes, and we want the right class's probability high.
```

```quiz
at: 1:37:07
reveal: 1:37:23
q: How do you pluck probs[0, ys[0]], probs[1, ys[1]], … in one go?
- probs[torch.arange(5), ys] (correct)
- probs[:, ys]
- probs[ys]
why: Two index tensors are paired up element by element: row k, column ys[k].
```

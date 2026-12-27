# Stage 14: Sampling from the neural net

**Watch:** 1:54:31 – 1:57:45 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=6871s
(sampling from the neural net, conclusion)

## Task

In `solution/makemore/nn.py` add:

```python
def sample_nn(W, itos, g, n):
    """Like stage 04's sample, but each next-character distribution comes from the net:
       softmax(logits(torch.tensor([ix]), W))."""
```

Draw with `torch.multinomial(p, num_samples=1, replacement=True, generator=g)`, one sample per
character, as before.

## Checks
- 10 names from a random `W` match the reference
- `W = log(P)` from the smoothed counting model: the same names as the reference
- a `W` that only allows `. → a → b → .` gives `ab.`

Then train a `W` with your `train`, and compare `sample_nn` with stage 04's `sample` from the
same seed. The names come out (almost) identical.

## Why
Two different ways to train gave one model. Counting and normalizing is simple, but only for
one character of context. The gradient-based version stays the same from here on: future
videos change only how the logits are computed, all the way to a Transformer. Softmax, the
loss, backward and the update stay as they are.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:55:41
reveal: 1:55:55
q: The trained net and the counting model sample with the same seed. What comes out?
- The same names: it's the same model (correct)
- Better names from the neural net
- Completely different names
why: Trained W is (close to) the log of the count table, so it gives the same distributions.
```

```quiz
at: 1:57:00
reveal: 1:57:14
q: As the models grow toward Transformers, what changes?
- Only the forward pass that computes the logits (correct)
- The loss function
- How the parameters are updated
why: The net always outputs logits, followed by softmax, negative log likelihood and gradient descent.
```

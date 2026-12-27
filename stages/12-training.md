# Stage 12: Backward, update, and the training loop

**Watch:** 1:38:36 – 1:47:49 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=5916s
(backward and update in PyTorch, putting everything together)

## Task

In `solution/makemore/nn.py` add:

```python
def train(xs, ys, W, steps, lr):
    """Gradient descent on W, in place, for steps steps. Return the list of losses, each one
       computed before that step's update."""
```

`W` arrives without `requires_grad`, so turn it on (`W.requires_grad = True`). Then each step,
in the video's order:

1. forward: `probs = softmax(logits(xs, W))`, `l = loss(probs, ys)`; record `l.item()`
2. backward: `W.grad = None`, then `l.backward()`
3. update: `W.data += -lr * W.grad`

Reuse your functions from stages 09–11.

## Checks
- 3 steps on emma at `lr=0.1`: the losses start at 3.77 and match the reference, as does `W`
- 20 steps on the whole dataset at `lr=50`: every loss and the final `W` match, and the loss goes down

Run it longer yourself: a few hundred steps at `lr=50` gets to about **2.46**, the counting
model's loss.

## Why
This is micrograd's loop with PyTorch doing the backward pass: it records every operation in
the forward pass, `backward()` fills in `W.grad`, and a step against the gradient lowers the
loss. Gradient descent ends up where counting got directly, and it keeps working when the
model is too big for a table.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:38:48
reveal: 1:38:55
q: To reset the gradient, the video sets W.grad = None instead of zeros. Why?
- It's more efficient, and PyTorch treats None as zero (correct)
- None means "don't compute a gradient"
- Zeros would cause an error
why: Either way the next backward() starts fresh instead of adding to the old gradient.
```

```quiz
at: 1:39:14
reveal: 1:39:21
q: What does PyTorch need before loss.backward() can fill in W.grad?
- W created with requires_grad=True (correct)
- A call to W.backward()
- W converted to float64
why: Leaf tensors don't track gradients by default; you have to opt in.
```

```quiz
at: 1:44:44
reveal: 1:45:06
q: Training on all the bigrams, what loss should the net end up near?
- About 2.45, what counting gave (correct)
- 0
- 3.76
why: It's the same model and the same information (only the previous character), just found by gradient descent.
```

```quiz
at: 1:47:12
reveal: 1:47:27
q: Counting got there too. Why bother with gradients?
- Tables blow up when you condition on more characters; neural nets scale (correct)
- Gradient descent finds a lower loss
- Counting can't be vectorized
why: With the last 10 characters as input there are far too many combinations to count. A net can still learn them.
```

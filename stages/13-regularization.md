# Stage 13: Regularization is smoothing

**Watch:** 1:47:49 – 1:54:31 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=6469s
(note 1: one-hot encoding just selects a row of W; note 2: model smoothing as a regularization loss)

## Task

Give `train` a regularization strength:

```python
def train(xs, ys, W, steps, lr, reg=0.0):
    """As before, but the loss is loss(probs, ys) + reg * (W**2).mean().
       The recorded losses include the regularization term."""
```

## Checks
- `reg=0.01` and `reg=1.0`: 20 steps on the whole dataset match the reference
- a strong `reg` gives flatter predictions (higher entropy) than `reg=0`
- leaving out `reg` is the same as `reg=0`

## Why
Two notes connect the net back to part 1. First, a one-hot vector times `W` just *selects a row*
of `W`, so `W` is the counts table, stored as log-counts. Second, `W` of all zeros gives
uniform predictions, so pulling `W` toward zero is smoothing. The `reg` term is that pull, and
its strength plays the role of the fake count: more `reg`, smoother model.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:48:08
reveal: 1:48:25
q: A one-hot vector with a 1 at index 5, times W. What do you get?
- Row 5 of W (correct)
- Column 5 of W
- The sum of W
why: Every other row is multiplied by 0. The input character just looks up its row, like indexing N in part 1.
```

```quiz
at: 1:51:15
reveal: 1:51:30
q: If every entry of W is 0, what does the net predict?
- The uniform distribution (correct)
- Always the . token
- Nothing; the logits are invalid
why: All logits are 0, exp gives all 1s, and normalizing gives 1/27 each.
```

```quiz
at: 1:53:50
reveal: 1:54:02
q: Turning up the regularization strength corresponds to…
- Adding more fake counts (correct)
- Using a larger learning rate
- Training on more data
why: The stronger the pull toward W = 0, the more uniform the predictions, just like a bigger smoothing count.
```

# Stage 09: One-hot inputs and a linear layer

**Watch:** 1:10:01 – 1:18:46 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=4201s
(feeding integers into neural nets with one-hot encodings, one linear layer of neurons as a matrix multiplication)

## Task

In `solution/makemore/nn.py` add:

```python
def logits(xs, W):
    """The neural net's outputs for a batch of character indices xs: one-hot encode xs into
       W.shape[0] classes, convert to float, and matrix-multiply with W."""
```

Use `F.one_hot` (`import torch.nn.functional as F`) with `num_classes=W.shape[0]`, then
`.float()` it (one_hot returns integers), then `@ W`.

## Checks
- `logits(xs, W)` for emma with the video's seeded 27×27 `W`: shape 5×27, values match
- a single neuron (`W` of shape 27×1) gives a 5×1 result
- the gradient reaches `W`

## Why
An integer index can't be an input: neurons *multiply* their inputs by weights, and
character 13 isn't "more" of anything than character 5. A one-hot vector turns the index
into 27 inputs where exactly one is 1. Then `xenc @ W` evaluates 27 neurons (one per column
of `W`) on every example at once. Entry `[i, j]` is the dot product of input `i` with neuron `j`'s
weights.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:10:12
reveal: 1:10:35
q: Why not feed the index 13 straight into a neuron?
- Weights multiply inputs, and a bigger index isn't "more" of anything (correct)
- Neural nets can only take values between 0 and 1
- PyTorch doesn't allow integer inputs
why: The index is a label, not a quantity. One-hot encoding gives each character its own input.
```

```quiz
at: 1:12:59
reveal: 1:13:07
q: F.one_hot(xs, num_classes=27) with int64 xs returns what dtype?
- int64, so cast it with .float() (correct)
- float32
- bool
why: one_hot returns the dtype it got and has no dtype argument. Neural nets want floats.
```

```quiz
at: 1:15:19
reveal: 1:15:36
q: xenc is 5×27 and W is 27×1. What shape is xenc @ W?
- 5×1 (correct)
- 27×1
- 5×27
why: The inner 27s are multiplied and summed away, giving one neuron's activation for each of the 5 inputs.
```

```quiz
at: 1:17:13
reveal: 1:17:36
q: With 27 neurons, what is entry [3, 13] of xenc @ W?
- The dot product of input 3 with column 13 of W (correct)
- W[3, 13]
- The sum of row 3 of W
why: Each column of W is one neuron's weights, and the matmul does every (input, neuron) dot product in parallel.
```

# Stage 08: A dataset for the neural net

**Watch:** 1:02:57 – 1:10:01 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=3777s
(part 2, the neural network approach: intro, creating the bigram dataset for the neural net)

## Task

Part 2 gets to the same model as part 1, but by gradient descent. In
`solution/makemore/nn.py` implement:

```python
def build_dataset(words, stoi):
    """(xs, ys): two int64 tensors with one entry per bigram. xs[k] is the index of the
       first character, ys[k] the index of the character that follows it ('.' around each word)."""
```

Make them with `torch.tensor(...)` (lowercase).

## Checks
- `['emma']` gives `xs = [0, 5, 13, 13, 1]`, `ys = [5, 13, 13, 1, 0]`, both `int64`
- the whole dataset: 228,146 examples, equal to the reference

## Why
A neural net learns from (input, label) pairs. Here every bigram is one: given `xs[k]`, the
right answer is `ys[k]`. The table from part 1 is gone. The net has to learn the same
statistics from these examples.

## torch.tensor vs torch.Tensor
`torch.Tensor([0, 5, 13])` (capital T) always makes `float32`. `torch.tensor([0, 5, 13])` infers
the dtype from the data and gives `int64`. Labels and indices must be integers.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:07:01
reveal: 1:07:09
q: How many training examples does emma give the neural net?
- 5 (correct)
- 4
- 6
why: .e, em, mm, ma, a. are five bigrams, so five (input, label) pairs.
```

```quiz
at: 1:09:02
reveal: 1:09:18
q: What dtype does torch.Tensor([0, 5, 13]) (capital T) have?
- float32 (correct)
- int64
- int32
why: The capital-T class always returns floats. Prefer lowercase torch.tensor, which keeps the integers.
```

# Stage 16: E02: Train, dev and test splits

**Watch:** 50:14 – 51:16 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=3014s
(recap: so far we only evaluated the loss on the training set)

## Task

The video's exercise E02: split the data 80/10/10, train only on the training split, and
evaluate on the others. In `solution/makemore/exercises.py` add:

```python
def split(words, seed=42):
    """(train, dev, test): shuffle a copy of words with random.Random(seed).shuffle, then cut it
       at n1 = int(0.8 * len) and n2 = int(0.9 * len). Don't shuffle the list you were given."""

def split_losses(train, dev, test, stoi, smoothing=1):
    """Count the bigram and trigram models on train only (with smoothing), and return
       {'bigram':  {'train': ..., 'dev': ..., 'test': ...},
        'trigram': {'train': ..., 'dev': ..., 'test': ...}}"""
```

`random.Random(42).shuffle(x)` gives the same order as `random.seed(42); random.shuffle(x)`,
which is how the later videos split.

## Checks
- the split sizes are 25626 / 3203 / 3204; the splits match the reference; together they are
  exactly the words; the input list is untouched
- `seed` is used
- all six losses match the reference

## Why
The training loss says how well the model fits what it has seen. To know how it does on new
names, evaluate on names it hasn't seen. A model that is much better on train than on dev has
memorized rather than learned. Compare the gap for the bigram model with the gap for the
trigram model: the trigram has far more parameters for the same data.

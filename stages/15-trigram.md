# Stage 15: E01: A trigram model

**Watch:** 1:45:52 – 1:47:49 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=6352s
(recap: why counting tables don't scale to more context)

## Task

The video's exercise E01: take two characters as input to predict the third. Count, as in
part 1. In `solution/makemore/exercises.py` implement:

```python
def trigrams(w):
    """The trigrams of w with two '.' in front and one at the end:
       trigrams('emma') == [('.', '.', 'e'), ('.', 'e', 'm'), ('e', 'm', 'm'), ('m', 'm', 'a'), ('m', 'a', '.')]"""

def trigram_counts(words, stoi):
    """N, a len(stoi)^3 int32 tensor: N[i, j, k] counts k following the pair i, j."""

def trigram_probabilities(N, smoothing=0):
    """Add smoothing, then normalize over the last dimension (keep it!)."""

def trigram_nll(words, P, stoi):
    """The average negative log likelihood of every trigram in words, as a float."""
```

You can import from `makemore.bigram`. Two leading dots mean every word gives `len(w) + 1`
examples, the same as the bigram model, so the losses are directly comparable.

## Checks
- `trigrams('emma')`
- the counts equal the reference; `N[0, 0].sum()` is 32033 (every name starts after `..`)
- `trigram_probabilities` with `smoothing=1` and `0.1` match, and every distribution sums to 1
- `trigram_nll` on all words with `smoothing=1` is about **2.2126**, better than the bigram's 2.4546

## Why
More context helps: two characters predict the next much better than one. But the table
has 27× more entries, and every extra character multiplies it by 27 again. That's what the
neural net approach avoids.

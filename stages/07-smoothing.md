# Stage 07: Smoothing with fake counts

**Watch:** 1:00:50 – 1:02:57 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=3650s
(model smoothing with fake counts)

## Task

Give `probabilities` a smoothing argument:

```python
def probabilities(N, smoothing=0):
    """Like before, but add smoothing to every count first. Still doesn't change N."""
```

## Checks
- `probabilities(N, smoothing=1)` equals the reference, and `probabilities(N)` with no smoothing still gives stage 05's result
- with `smoothing=1`, `nll(['andrejq'])` is finite, and the whole dataset is about **2.4546**
- `smoothing=1_000_000` makes every row nearly uniform
- `N` is unchanged

## Why
A zero count makes the model *certain* a bigram can't happen, so one unusual name gets an
infinite loss. A fake count for every pair fixes that. The more you add, the smoother (more
uniform) the model gets. Stage 13 shows a neural net doing the same thing.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 1:01:01
reveal: 1:01:32
q: Appending q to andrej makes the loss infinite. Why?
- jq never occurs in the data, so P is 0 and log(0) is −∞ (correct)
- The name is too long
- q isn't in the vocabulary
why: The model says the name is impossible, 0% likely, which is a strong claim for something merely unusual.
```

```quiz
at: 1:02:05
reveal: 1:02:12
q: What happens if you add a fake count of 1,000,000 instead of 1?
- The model becomes nearly uniform (correct)
- The loss becomes 0
- Nothing changes
why: The real counts are at most a few thousand, so they barely matter next to a million.
```

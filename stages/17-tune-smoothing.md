# Stage 17: E03: Tune the smoothing on dev

**Watch:** 1:00:50 – 1:02:57 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=3650s
(recap: model smoothing with fake counts)
1:50:18 – 1:54:31 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=6618s
(recap: smoothing as regularization)

## Task

The video's exercise E03. In `solution/makemore/exercises.py` add:

```python
def tune_smoothing(train, dev, stoi, candidates):
    """(best, dev_losses): count the trigram model on train once, then for each smoothing in
       candidates compute its trigram_nll on dev. best is the candidate with the lowest dev loss."""
```

Afterwards, try it yourself: print the train and dev losses for each candidate, then
evaluate the best setting on test, once, at the end.

## Checks
- the dev loss for each of `[0.01, 0.1, 0.5, 1, 2, 5, 10]` matches the reference, and so does `best`
- from `[3, 20]` it picks 3

## Why
Smoothing is a hyperparameter: training can't choose it, because on the training set less
smoothing always looks better. The dev set chooses it instead. The test set stays untouched
until the very end, so its loss is an honest estimate.

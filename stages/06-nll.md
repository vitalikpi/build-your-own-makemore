# Stage 06: The negative log likelihood

**Watch:** 50:14 – 1:00:50 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=3014s
(loss function: the negative log likelihood of the data under our model)

## Task

In `solution/makemore/bigram.py` add:

```python
def nll(words, P, stoi):
    """The average negative log likelihood of every bigram in words (with '.' before and after
       each word) under P, as a float. Lower is better; 0 means every prediction was certain."""
```

For each bigram, look up `P[ix1, ix2]` and take its log. Add those up, negate, and divide by
the number of bigrams.

## Checks
- `nll` of `emma`, `olivia`, `ava`, and of the whole dataset (about **2.454**)
- `andrej` matches the reference, and `andrejq` is `inf`

## Why
To improve a model you need one number that says how good it is. The likelihood (the
product of all the probabilities) would do, but it's a tiny number. The log turns the product
into a sum, and `-` turns "high is good" into a loss where "low is good". The average makes it
independent of the dataset's size. Maximizing likelihood and minimizing this loss are the
same problem.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 52:15
reveal: 52:30
q: With 27 characters, what probability would a model that knows nothing give each one?
- About 4% (1/27) (correct)
- 50%
- 27%
why: Anything well above 4% means the model has learned something from the bigrams.
```

```quiz
at: 53:50
reveal: 54:03
q: Why work with the log likelihood instead of the likelihood itself?
- A product of 228,146 probabilities below 1 is an unusably tiny number (correct)
- The log makes the model more accurate
- Probabilities can be negative
why: log(a·b·c) = log a + log b + log c, so the product becomes a well-behaved sum.
```

```quiz
at: 56:35
reveal: 56:51
q: The log likelihood is −38 here. Why negate it?
- A loss should be low when the model is good (correct)
- Logs of probabilities are always positive
- To make it an average
why: The log likelihood is at most 0, and higher is better. The negative log likelihood is at least 0, and lower is better.
```

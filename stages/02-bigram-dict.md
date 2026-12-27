# Stage 02: Counting bigrams in a Python dict

**Watch:** 6:24 – 12:45 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=384s
(exploring the bigrams in the dataset, counting bigrams in a python dictionary)

## Task

In `solution/makemore/bigram.py` implement:

```python
def bigrams(w):
    """The bigrams of word w with the video's special tokens, as a list of tuples:
       bigrams('emma') == [('<S>', 'e'), ('e', 'm'), ('m', 'm'), ('m', 'a'), ('a', '<E>')]"""

def count_bigrams_dict(words):
    """{bigram: how often it occurs in all the words}, e.g. {('<S>', 'e'): 1531, ...}"""
```

Use the `zip(chs, chs[1:])` trick from the video, and `b.get(bigram, 0) + 1` to count.

## Checks
- `bigrams('emma')`
- `count_bigrams_dict(['emma', 'olivia', 'ava'])`: `('a', '<E>')` occurs 3 times
- the counts over the whole dataset; the most common bigram is `('n', '<E>')`, 6763 times

## Why
Counting is the simplest way to learn which characters follow which: how often each pair
occurs in the training set *is* the bigram model. Without the `<S>` and `<E>` tokens you'd
lose what starts and ends a name.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 7:20
reveal: 7:37
q: w is 'emma' and w[1:] is 'mma'. How many pairs does zip(w, w[1:]) give?
- 3 (correct)
- 4
- 5
why: zip stops as soon as the shorter iterator runs out, so you get em, mm, ma.
```

```quiz
at: 7:59
reveal: 8:15
q: Why add the special start and end tokens?
- So the model also learns which characters start and end a name (correct)
- To make every word the same length
- Python's zip needs them
why: "e is likely to come first" and "a is likely to come last" are information too, and the plain letter pairs miss them.
```

```quiz
at: 12:18
reveal: 12:25
q: Over all 32,033 names, which bigram do you think is the most common?
- n followed by <E>: lots of names end in n (correct)
- a followed by n
- <S> followed by a
why: ('n', '<E>') occurs 6763 times; ('a', '<E>') and ('a', 'n') are close behind.
```

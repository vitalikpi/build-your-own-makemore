# Stage 04: Sampling from the model

**Watch:** 24:02 – 36:17 — https://www.youtube.com/watch?v=PaCmpygFfXo&t=1442s
(sampling from the model)

## Task

In `solution/makemore/bigram.py` add:

```python
def sample(N, itos, g, n):
    """n names sampled from the counts N, using torch.Generator g. Each name is a string
       ending in the '.' that stopped it, like 'mor.'"""
```

The video's loop: start at `ix = 0`; take row `N[ix]`, convert it to float and normalize it into
`p`; draw the next index with
`torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()`; append `itos[ix]`;
stop once you've drawn 0.

The tests seed `g` like the video (`torch.Generator().manual_seed(2147483647)`), so you and the
reference draw the same random numbers. Draw exactly one sample per character and use
nothing else from `g`.

Newer PyTorch versions sample differently from the one in the video, so your names won't be
`mor.`, `axx.`, … (with PyTorch 2 they begin `cexze.`, `momasurailezitynn.`). They will match
the reference.

## Checks
- 20 names equal the reference's with the same seed
- every name ends with `.`, and has no other `.`
- counts that only allow `. → a → b → .` always give `ab.`

## Why
Sampling is how a language model *makes more*: feed a character in, get a distribution over
the next one, draw from it, repeat. The names are bad, because the model sees only one
character back. But compare them with the uniform model's garbage (`torch.ones(27) / 27`):
they're clearly more name-like.

<!-- Quiz: the video pauses at each `at:` and asks; `reveal:` is where Karpathy answers. -->

```quiz
at: 28:24
reveal: 28:32
q: Why pass replacement=True to torch.multinomial?
- Without it, an index can't be drawn again once it has been drawn (correct)
- It makes the draw deterministic
- It's required when using a generator
why: With replacement, a drawn index goes back into the pool. The default is False, so be careful.
```

```quiz
at: 30:22
reveal: 30:30
q: torch.multinomial(p, num_samples=1, ...) returns the index 13 as what?
- A tensor wrapping 13; .item() gives the int (correct)
- The int 13
- The character m
why: Indexing and most torch functions give tensors back; .item() pops out the Python number.
```

```quiz
at: 34:14
reveal: 34:47
q: The samples look terrible. Is the sampling code wrong?
- No, a bigram model just doesn't know anything before the last character (correct)
- Yes, the probabilities aren't normalized
- Yes, the generator is wrong
why: When it produces a lone h, it doesn't know h is the first letter, only that h was the last one and names often end after h.
```

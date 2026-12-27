# Build your own makemore

Learn how language models work: counting, sampling, the negative log likelihood, and the same
model trained as a neural net in PyTorch.

**19 stages · Python · PyTorch**

**[Start building →](https://cs-crafters.github.io/build-your-own-makemore/)**

## What you'll build

This challenge follows Andrej Karpathy's lecture
[The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo).
It's the next step after [build-your-own-micrograd](https://github.com/cs-crafters/build-your-own-micrograd).

You'll build the first model of [makemore](https://github.com/karpathy/makemore): a
character-level bigram language model trained on 32,033 names, first by counting, then as a
neural net with gradient descent. Both get the same loss and generate the same new names.
The last five stages are the video's exercises: a trigram model, train/dev/test splits,
tuning smoothing, embedding lookups and `F.cross_entropy`.

Each stage is checked against a reference implementation: every count, probability, loss and
gradient must match.

## Stages

1. [Reading the dataset](stages/01-dataset.md)
2. [Counting bigrams in a Python dict](stages/02-bigram-dict.md)
3. [Counting into a 2D tensor, with one `.` token](stages/03-count-tensor.md)
4. [Sampling from the model](stages/04-sampling.md)
5. [Broadcasting: normalize the rows](stages/05-broadcasting.md)
6. [The negative log likelihood](stages/06-nll.md)
7. [Smoothing with fake counts](stages/07-smoothing.md)
8. [A dataset for the neural net](stages/08-nn-dataset.md)
9. [One-hot inputs and a linear layer](stages/09-one-hot.md)
10. [Softmax: from logits to probabilities](stages/10-softmax.md)
11. [The vectorized loss](stages/11-vectorized-loss.md)
12. [Backward, update, and the training loop](stages/12-training.md)
13. [Regularization is smoothing](stages/13-regularization.md)
14. [Sampling from the neural net](stages/14-sample-nn.md)
15. [E01: A trigram model](stages/15-trigram.md)
16. [E02: Train, dev and test splits](stages/16-splits.md)
17. [E03: Tune the smoothing on dev](stages/17-tune-smoothing.md)
18. [E04: Index instead of one-hot](stages/18-indexing.md)
19. [E05: `F.cross_entropy`](stages/19-cross-entropy.md)

## How it works

1. **Fork** [this repo](https://github.com/cs-crafters/build-your-own-makemore/fork) and turn
   on GitHub Pages (Settings → Pages → branch `main`, folder `/`). Your fork gets its own
   progress page.

2. **Clone** your fork, with `--recursive` (the page lives in a submodule):

   ```sh
   git clone --recursive https://github.com/<you>/build-your-own-makemore.git
   cd build-your-own-makemore
   ```

3. **Run the tests.** Stage 01 fails until you write it:

   ```sh
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ./grad test
   ```

4. **Build.** Each stage gives you a segment of the video and one piece to write. Read it at
   `https://<you>.github.io/build-your-own-makemore/` or with `./grad show`. Once the tests
   pass, `./grad submit` commits, pushes and unlocks the next stage.

Finish stage 19 and your page becomes a certificate you can share.

---

Prefer offline? Skip the fork: clone this repo and run `./grad site` to open the same page
locally. All commands: `./grad help`.

The dataset `names.txt` and the reference implementation follow Andrej Karpathy's
[makemore](https://github.com/karpathy/makemore) (MIT). The page is
[crafters-ui](https://github.com/cs-crafters/crafters-ui), shared by all the cs-crafters courses.

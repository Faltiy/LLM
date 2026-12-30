# Training runs

Results of training the models, so that changes can be compared.

## First GPT runs on The Wizard of Oz

These runs use [gpt-v1.ipynb](../gpt-v1.ipynb) with its settings (`block_size = 64`, `batch_size = 128`, `n_embd = 384`, `dropout = 0.2`, seed 1337), except for what the table lists. They ran on an RTX 3060. Run A is the starting point.

| Run | Learning rate | `n_head` | `n_layer` | Parameters | Steps | Train loss | Val loss | Lowest val loss | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | `3e-4` | 4 | 4 | 7,173,960 | 1,000 | 1.157 | 1.352 | 1.352 at 1,000 | 148 s |
| B | `1e-3` | 4 | 4 | 7,173,960 | 1,000 | 0.950 | 1.343 | 1.332 at 800 | 145 s |
| C | `1e-4` | 4 | 4 | 7,173,960 | 1,000 | 1.455 | 1.543 | 1.543 at 1,000 | 146 s |
| D | `3e-4` | 8 | 8 | 14,267,208 | 1,000 | 0.956 | 1.331 | 1.331 at 1,000 | 336 s* |
| E | `3e-4` | 4 | 4 | 7,173,960 | 2,000 | 0.905 | 1.332 | 1.325 at 1,700 | 281 s |

Losses are averages over 100 batches (`estimate_loss`), measured at the last step. The time covers the training loop, including a loss report every 100 steps.

\* Timed once, so this may be too high: earlier runs of A and B took about 100 s longer than the repeats in the table, probably because something else was using the GPU.

### What the runs show

- **The GPT beats the bigram model.** The bigram model stops at a loss of about 2.34. All five runs are far below that.
- **`1e-4` is too slow.** After 1,000 steps, run C was still well behind the others.
- **`1e-3` learns faster, but gets no further.** Run B's validation loss stopped falling after about 600 to 800 steps. Run A needed more steps to get to the same place.
- **A bigger model didn't help much here.** Run D has twice the parameters of run A and was ahead after 1,000 steps, but no better than the small model with 2,000 steps (run E).
- **The limit is the book.** Runs B, D and E all level off at a validation loss of about 1.33 while the training loss keeps falling. That is overfitting: the model starts to memorise its 80% of the book. More text should help more than more steps, which is what [section 7](https://github.com/Faltiy/LLM/issues/7) is for.

**How far to trust small differences:** these are single runs with one seed. Repeating A and B with the same seed changed the losses by up to 0.001 and 0.026, because the GPU isn't fully deterministic. So B, D and E are too close to rank.

### Loss as a rough accuracy

`exp(-loss)` turns a loss back into a probability: roughly the chance the model gives to the right next character. The video reads a loss of 1.01 as about 36% this way.

| | Val loss | `exp(-loss)` |
| --- | --- | --- |
| Equal chances for all 72 characters | 4.277 | 1.4% |
| Bigram model | about 2.34 | 10% |
| Run C | 1.543 | 21% |
| Run A | 1.352 | 26% |
| Run D | 1.331 | 26% |

It isn't a true accuracy, which would count how often the model's first choice is right. It is an average (the geometric mean) of the probabilities given to the right characters, so a few very bad guesses pull it down a lot.

### Sample

500 characters from run D, which had the lowest final validation loss by a hair, with dropout off and seed 1337:

```text
of the body rooms where, reached the Emerald City in at the people. So, he led
herself to do as chasit the mouse creature many measure I can I shall
never to know so my shout.”

“Mecking the distance,” replied the Scarecrow. “I’ll to sundo first that it was
one a very terrible. If you find the little door and put when the
little girl, and the night dread in the one, and Toto had even fiteld to her
neck. Ke and ratuuse of you. How do you again they had been once with her owner
coming. But the Sca
```

Most words are real, and the quotes, names and line lengths look like the book, but the sentences don't make sense.

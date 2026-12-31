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

**What these runs can't tell:**

- Run D doubles `n_head` and `n_layer` together, so it can't show which of the two made the difference.
- Every run keeps one learning rate from start to finish, with no warm-up. That includes the post-norm and pre-norm comparison below, and post-norm is [the one that needs warm-up more](transformer.md).
- The commit each run used wasn't written down. New runs should list it.
- Run A's settings appear more than once in this file with slightly different losses. That is the variation between repeats described above, not a change in the settings.
- `gpt-v1.ipynb` now keeps its small checks away from the training run's random numbers. That changed the starting weights for seed 1337, so new runs won't repeat the numbers in this file exactly.

### Loss as a probability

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

## Post-norm against pre-norm

[Issue #68](https://github.com/Faltiy/LLM/issues/68) tests the video's claim that post-norm trains better for small models. The two orders are `x = ln(x + f(x))` (post-norm) and `x = x + f(ln(x))` (pre-norm); [notes/transformer.md](transformer.md#layernorm-the-norm-and-where-it-goes) explains them. The runs use the settings of run A, with `pre_norm` as the only difference. Both orders have 7,173,960 parameters, and with the same seed they start from the same weights.

**1,000 steps, three seeds**

| Seed | Post-norm train | Pre-norm train | Post-norm val | Pre-norm val |
| --- | --- | --- | --- | --- |
| 1337 | 1.152 | 1.043 | 1.350 | 1.331 |
| 1338 | 1.157 | 1.036 | 1.356 | 1.326 |
| 1339 | 1.155 | 1.034 | 1.357 | 1.329 |
| Average | 1.155 | 1.038 | 1.354 | 1.328 |

**2,000 steps, seed 1337**

![Training and validation loss over 2,000 steps. Pre-norm's training loss is lower from about step 300. Its validation loss is lower until about step 1,200 and rises after that, while post-norm's stays level.](images/post-norm-pre-norm.svg)

| Step | Post-norm train | Pre-norm train | Post-norm val | Pre-norm val |
| --- | --- | --- | --- | --- |
| 0 | 4.338 | 4.362 | 4.340 | 4.365 |
| 100 | 2.229 | 2.316 | 2.239 | 2.319 |
| 200 | 1.800 | 1.831 | 1.835 | 1.873 |
| 300 | 1.598 | 1.561 | 1.665 | 1.652 |
| 500 | 1.384 | 1.320 | 1.498 | 1.460 |
| 800 | 1.227 | 1.133 | 1.393 | 1.364 |
| 1,000 | 1.153 | 1.042 | 1.351 | 1.323 |
| 1,200 | 1.096 | 0.966 | 1.330 | 1.320 |
| 1,500 | 1.019 | 0.858 | 1.319 | 1.333 |
| 1,800 | 0.952 | 0.756 | 1.331 | 1.371 |
| 2,000 | 0.905 | 0.680 | 1.341 | 1.426 |

| | Post-norm | Pre-norm |
| --- | --- | --- |
| Lowest val loss | 1.319 at 1,500 | 1.320 at 1,200 |
| Time | 266 s | 274 s |

**Which won:** pre-norm learned faster, but neither reached a better validation loss, so the video's claim that post-norm trains better didn't hold here.

- **Pre-norm was ahead at 1,000 steps for all three seeds**, by 0.020 to 0.030 on the validation set. Post-norm was ahead only at the start, up to about step 100 to 200.
- **The lead didn't last.** In the longer run both orders got down to about 1.32, the same limit the runs above ran into.
- **Pre-norm also overfitted sooner.** Its validation loss rose from 1.320 to 1.426 by step 2,000, while post-norm's only went from 1.319 to 1.341. With pre-norm it matters more to stop at the right step, or to have more text.

The longer comparison is one seed, and this is one model size on one small book. It doesn't say which order is better on OpenWebText or with more layers. The notebook keeps post-norm, as in the video.

## With and without the final LayerNorm

The video says it will remove the final LayerNorm (`ln_f`) later and compare, but never does. [Issue #69](https://github.com/Faltiy/LLM/issues/69) does it here. The runs use the settings of run A, with `final_norm` as the only difference: `False` replaces `ln_f` with `nn.Identity()`, which returns its input unchanged. That takes away 768 of the 7,173,960 parameters. With the same seed, both models start from the same weights.

**1,000 steps, three seeds**

| Seed | Train, with | Train, without | Val, with | Val, without |
| --- | --- | --- | --- | --- |
| 1337 | 1.152 | 1.152 | 1.350 | 1.350 |
| 1338 | 1.157 | 1.157 | 1.356 | 1.355 |
| 1339 | 1.155 | 1.156 | 1.357 | 1.359 |
| Average | 1.155 | 1.155 | 1.354 | 1.355 |

The runs with `ln_f` are the post-norm runs from the section above. Repeating seed 1337 gave 1.151 and 1.349.

**The difference:** none that we can measure. With the same seed, the validation losses are at most 0.002 apart, no more than repeating the same run can change them, and neither side is ahead for all three seeds.

That fits how the model is built. With post-norm, the last block already ends in a LayerNorm, so `ln_f` normalises something that is already normalised. Before training it changes almost nothing, and both models start at the same loss (4.340 on the validation set for seed 1337).

This only covers post-norm. With `pre_norm = True`, `ln_f` is the only thing that normalises the last block's output, so it could matter there; we haven't tested that. The times aren't compared, because something else was using the GPU during the runs without `ln_f`. The notebook keeps `ln_f`, as in the video.

## Gradient clipping

[Issue #92](https://github.com/Faltiy/LLM/issues/92) limits the gradient norm to 1.0 on every step (`max_grad_norm`), to stop one bad batch from blowing the weights up. This run uses the settings of run A, with seed 1337 and 1,000 steps. The norms are from before clipping.

![The gradient norm over 1,000 steps. It starts at 3.95, falls below 1 within 10 steps and spikes to 3.56 around step 100. After that it stays close to 1, and the peaks above the limit get smaller and rarer.](images/gradient-norm.svg)

**How often clipping kicked in:** on 222 of the 1,000 steps (22%).

| Steps | Clipped | Median norm | Largest norm |
| --- | --- | --- | --- |
| 0 to 99 | 22 | 0.64 | 3.95 |
| 100 to 199 | 37 | 0.90 | 3.56 |
| 200 to 299 | 53 | 1.01 | 1.64 |
| 300 to 399 | 16 | 0.89 | 1.22 |
| 400 to 499 | 26 | 0.92 | 1.24 |
| 500 to 599 | 28 | 0.93 | 1.34 |
| 600 to 699 | 21 | 0.88 | 1.51 |
| 700 to 799 | 8 | 0.87 | 1.06 |
| 800 to 899 | 4 | 0.88 | 1.02 |
| 900 to 999 | 7 | 0.86 | 1.22 |

- **Most clips were small.** Half of the clipped steps had a norm of 1.10 or less, so they were scaled down by less than 10%. Only 7 steps were above 2: the first three, and two short spikes at steps 66 to 67 and 102 to 103.
- **The limit is close to the usual norm here.** The median over the whole run was 0.89, so ordinary steps go over 1.0 too, not only bad batches.

| Seed 1337, 1,000 steps | Train loss | Val loss |
| --- | --- | --- |
| Without clipping (from the sections above) | 1.152 | 1.350 |
| With clipping | 1.136 | 1.346 |

**Did it help?** This run can't tell. The validation loss is 0.004 lower, but it is one seed, and the runs without clipping never blew up, so there was nothing for clipping to rescue. The notebook keeps it on as a safety net for longer runs and other data.

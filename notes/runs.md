# Training runs

Results of training the models, so that changes can be compared.

## First GPT runs on The Wizard of Oz

These runs use [gpt-v1.ipynb](../gpt-v1.ipynb) with its settings (`block_size = 64`, `batch_size = 128`, `n_embd = 384`, `dropout = 0.2`, seed 1337), except for what the table lists. They ran on an RTX 3060. Run A is the starting point. Each run started from new weights, so to repeat one, move both `model-01.pt` and `best.pt` aside first. Otherwise the notebook keeps training the saved model.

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

## Learned against sinusoidal positions

[Issue #70](https://github.com/Faltiy/LLM/issues/70) compares the learned position table with the fixed sine and cosine waves of the original transformer (`learned_positions = False`). The runs use the settings of run A, without gradient clipping, and three kinds of position vector:

- **Learned:** the embedding table, which starts at random with a standard deviation of 0.02. These are the post-norm runs from the sections above.
- **Waves:** the sines and cosines as they are, between -1 and 1. Their typical size (root mean square) is 0.71, about 35 times that of the token embeddings they are added to.
- **Small waves:** the same waves multiplied by 0.028, so their typical size is 0.02, like the learned table at the start. This was only for the experiment; the notebook has no setting for it.

The waves have nothing to learn, which takes away 24,576 of the 7,173,960 parameters (0.3%). The same seed doesn't give the same starting weights here, because the learned table uses up random numbers that the waves don't need.

**1,000 steps, three seeds**

| Seed | Train, learned | Train, waves | Train, small waves | Val, learned | Val, waves | Val, small waves |
| --- | --- | --- | --- | --- | --- | --- |
| 1337 | 1.153 | 1.377 | 1.147 | 1.351 | 1.485 | 1.357 |
| 1338 | 1.157 | 1.385 | 1.155 | 1.356 | 1.497 | 1.361 |
| 1339 | 1.155 | 1.374 | 1.152 | 1.357 | 1.480 | 1.358 |
| Average | 1.155 | 1.379 | 1.151 | 1.354 | 1.487 | 1.359 |

**2,000 steps, seed 1337**

![Training and validation loss over 2,000 steps. The learned positions and the small waves follow the same line. The full-size waves start much slower and only catch up on the validation loss at the end.](images/learned-sinusoidal-positions.svg)

| Step | Train, learned | Train, waves | Train, small waves | Val, learned | Val, waves | Val, small waves |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 4.338 | 4.326 | 4.372 | 4.340 | 4.326 | 4.371 |
| 100 | 2.229 | 3.045 | 2.174 | 2.239 | 3.058 | 2.188 |
| 200 | 1.800 | 2.330 | 1.786 | 1.835 | 2.332 | 1.832 |
| 300 | 1.598 | 2.145 | 1.584 | 1.665 | 2.155 | 1.654 |
| 500 | 1.384 | 1.774 | 1.377 | 1.498 | 1.826 | 1.489 |
| 800 | 1.227 | 1.491 | 1.220 | 1.393 | 1.571 | 1.384 |
| 1,000 | 1.153 | 1.377 | 1.147 | 1.351 | 1.485 | 1.357 |
| 1,200 | 1.096 | 1.291 | 1.093 | 1.330 | 1.430 | 1.348 |
| 1,500 | 1.019 | 1.209 | 1.017 | 1.319 | 1.371 | 1.322 |
| 1,800 | 0.952 | 1.132 | 0.943 | 1.331 | 1.338 | 1.334 |
| 2,000 | 0.905 | 1.093 | 0.899 | 1.341 | 1.328 | 1.344 |

| | Learned | Waves | Small waves |
| --- | --- | --- | --- |
| Lowest val loss | 1.319 at 1,500 | 1.328 at 2,000 | 1.322 at 1,500 |

**Which is better here:** learned positions, but only because of the size of the waves. Used as they are, the waves were behind for all three seeds, by 0.12 to 0.14 on the validation set after 1,000 steps. Scaled down, they did as well as the learned table: 0.001 to 0.006 behind, which is too close to call.

- **Big waves probably drown out the characters.** At the start, the sum of the two vectors is almost all position, so the model has to make the token embeddings bigger before it can tell characters apart easily. That is what it did: the typical size of its token embeddings grew from 0.02 to about 0.07 in 1,000 steps, and only to 0.024 with the small waves (seeds 1338 and 1339).
- **The big waves catch up late.** Their lowest validation loss was at the last step, so they may not have finished improving. All three get down to about 1.32 to 1.33, the limit the other runs on this book ran into.
- **The paper scales too, the other way round.** It multiplies the token embeddings by `sqrt(n_embd)` instead of shrinking the waves. It also found that learned positions and waves gave nearly the same results, which fits the small waves here.

**Why GPT models use learned positions:** the first GPT paper says that it uses them instead of the waves, but not why. These runs show some practical reasons: they work without choosing a scale, and they cost almost no extra parameters. The paper's argument for waves was that they might carry over to texts longer than the ones in training. A GPT gives that up, because it never reads more than `block_size` tokens at once.

This is one model size on one small book, and the longer comparison is one seed. The times aren't compared, because other programs were using the GPU. The notebook keeps learned positions, as in the video.

## Checking the OpenWebText files

[Issue #80](https://github.com/Faltiy/LLM/issues/80): before training on 40 GB of text, look for anything that would turn into a strange loss curve. `python corpus_check.py` wrote these tables on the files from `data_extract.py` (all 20,610 `.xz` files). It took 2 minutes 50 seconds.

### 1,000 random chunks from each file

Each chunk is 8,191 bytes from a random place, the way `get_random_chunk` reads them (seed 1337).

| File | Bytes | Chunks | `\r` in chunks | Cut characters (bytes) | Bad UTF-8 (bytes) |
| --- | --- | --- | --- | --- | --- |
| `output_train.txt` | 35,787,387,838 | 1,000 | 0 | 27 | 0 |
| `output_val.txt` | 3,977,778,143 | 1,000 | 0 | 20 | 0 |

- **No carriage returns.** `data_extract.py` already removes them, so the `.replace('\r', '')` in `get_random_chunk` finds nothing to do. The full count below agrees: 0 in 39,414,617,157 characters.
- **No broken UTF-8.** The only bytes that don't decode are the pieces of a character cut by the start or end of a chunk: 27 bytes in 1,000 training chunks, 20 in validation. `get_random_chunk` drops those, so a chunk can come out a character or two short, as its docstring says.

### Every character in the two files

| | |
| --- | --- |
| Characters in the files | 39,414,617,157 |
| Different characters | 32,171, exactly the ones in `vocab.txt` |
| Code points with no character assigned (Unicode 16.0) | 246 |
| `U+FFFD`, the replacement character | 266,986 |

| Appears | Characters | Share of vocab.txt | Share of the text |
| --- | --- | --- | --- |
| at most 1 times | 9,391 | 29.2% | 0.000024% |
| at most 10 times | 20,150 | 62.6% | 0.000134% |
| at most 100 times | 26,646 | 82.8% | 0.000734% |
| at most 1,000 times | 30,474 | 94.7% | 0.004038% |

**Most of the vocabulary almost never appears.** 9,391 characters (29%) appear exactly once in 39 billion, and 94.7% of the vocabulary together makes up 0.004% of the text. Each of them still costs a row of the token embedding and a column of the LM head: 768 parameters at `n_embd = 384`, about 23.4 million of the 31.9 million in `training.py`'s model. A character's embedding row only changes when that character is in a batch, so for most of these it stays at its random start for a whole run. [Issue #81](https://github.com/Faltiy/LLM/issues/81) is the experiment that drops them, and these counts are its input.

**The 266,986 replacement characters are damaged punctuation, and the damage came with the download.** The first 200 MB of `output_val.txt` hold 1,131 of them. Most stand where a quote, an apostrophe or a dash belongs, as in `That�s not for me to do,� he said` and `don�t`; most of the rest come in runs of several in a row, where whole words are lost. They look like pages saved in Windows-1252, where `’` is the single byte `0x92`, so [issue #100](https://github.com/Faltiy/LLM/issues/100) taught `data_extract.py` to read such bytes as Windows-1252. A scan of all 20,610 `.xz` files then showed that `data_extract.py` never made a single `�`:

| | |
| --- | --- |
| Pages | 8,013,769 |
| Pages that aren't valid UTF-8 | 0 |
| `U+FFFD` stored in the pages, as the valid UTF-8 bytes `EF BF BD` | 266,986, in 11,484 pages |

Every one was already in the files when they were packed, so whatever the original bytes were, they are gone, and re-running the extraction gives the same text. The Windows-1252 reading stays in `data_extract.py` as a safeguard for other copies of the corpus; on this one, every page takes the UTF-8 path. The model learns `�` as one more character: a 300-step test run of `training.py` already wrote it twice in a 200-character sample. Cleaning it up would mean guessing what each one stood for, such as `’` between two letters.

### The 50 rarest characters

All 50 appear once. Code points with nothing to show are unassigned in Unicode 16.0.

| Code point | Character | Count |
| --- | --- | --- |
| U+01BB | ƻ | 1 |
| U+02EA | ˪ | 1 |
| U+02EB | ˫ | 1 |
| U+02EC | ˬ | 1 |
| U+02F2 | ˲ | 1 |
| U+02FB | ˻ | 1 |
| U+02FE | ˾ | 1 |
| U+0371 | ͱ | 1 |
| U+0378 |  | 1 |
| U+0379 |  | 1 |
| U+0488 | ҈ | 1 |
| U+04CB | Ӌ | 1 |
| U+04F6 | Ӷ | 1 |
| U+04FC | Ӽ | 1 |
| U+04FD | ӽ | 1 |
| U+0506 | Ԇ | 1 |
| U+0509 | ԉ | 1 |
| U+050A | Ԋ | 1 |
| U+050E | Ԏ | 1 |
| U+0513 | ԓ | 1 |
| U+051E | Ԟ | 1 |
| U+051F | ԟ | 1 |
| U+0521 | ԡ | 1 |
| U+0527 | ԧ | 1 |
| U+0528 | Ԩ | 1 |
| U+052D | ԭ | 1 |
| U+052F | ԯ | 1 |
| U+0557 |  | 1 |
| U+0558 |  | 1 |
| U+0588 | ֈ | 1 |
| U+05A2 | ֢ | 1 |
| U+05CA |  | 1 |
| U+05CB |  | 1 |
| U+05EE |  | 1 |
| U+05F5 |  | 1 |
| U+05F7 |  | 1 |
| U+05FD |  | 1 |
| U+061D | ؝ | 1 |
| U+074B |  | 1 |
| U+0754 | ݔ | 1 |
| U+0758 | ݘ | 1 |
| U+075D | ݝ | 1 |
| U+075F | ݟ | 1 |
| U+0760 | ݠ | 1 |
| U+0766 | ݦ | 1 |
| U+0769 | ݩ | 1 |
| U+076A | ݪ | 1 |
| U+0770 | ݰ | 1 |
| U+0771 | ݱ | 1 |
| U+0772 | ݲ | 1 |

## Generating with dropout off

[Issue #77](https://github.com/Faltiy/LLM/issues/77): in the video, `chatbot.py` never calls `model.eval()`, so dropout drops a fifth of the activations while it writes, and generating also records gradients it never uses. Here `generate` has `@torch.no_grad()`, and `gpt-v1.ipynb` and `chatbot.py` call `model.eval()` before generating; the notebook calls `model.train()` again before training goes on.

Measured on a model from a 300-step `training.py` run (31,858,091 parameters), on an RTX 3060 with PyTorch 2.16.0, starting from a newline:

| | Result |
| --- | --- |
| Eval mode, seed 1337, generated twice | the same 150 characters both times |
| Training mode (dropout on), seed 1337 | also the same both times, but different from eval mode |
| Peak GPU memory above the model, with `no_grad` | 9.4 MiB |
| The same without `no_grad` (`generate.__wrapped__`) | 19.3 MiB |

Each figure was the same in three runs, and the same for 150 and for 500 new characters. The memory doesn't grow with the length because each new character is a whole number picked by `torch.multinomial`, which no gradient can flow through, so each step's record of the computation is thrown away when the next one starts. Dropout repeats with the seed too, so the reason to turn it off is that it writes with a thinned model, not that the text changes from run to run.


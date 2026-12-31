# LLM from scratch

A small GPT-style language model built from scratch in Python and PyTorch. It starts with a character-level bigram model trained on *The Wizard of Oz*, grows into a transformer, and then trains on OpenWebText. It follows the freeCodeCamp course [Create a Large Language Model from Scratch with Python](https://www.youtube.com/watch?v=UU1WVnMk4E8) by Elliot Arledge ([course code](https://github.com/Infatoshi/fcc-intro-to-llms)).

The work is split into [issues](https://github.com/Faltiy/LLM/issues), grouped by section of the course.

## Run it

### Setup

Tested on Windows 11 with Python 3.14, PyTorch 2.16.0 (CUDA 13.2 build) and an NVIDIA RTX 3060. Run these in Command Prompt (`cmd`) from the repo folder:

```bat
py -3.14 -m venv cuda
cuda\Scripts\activate.bat
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements-dev.txt
```

In PowerShell, activate with `.\cuda\Scripts\Activate.ps1` instead. Windows blocks that script by default ("running scripts is disabled on this system"); if you see that error, use Command Prompt. The prompt starts with `(cuda)` once the environment is active.

`requirements-dev.txt` holds everything in `requirements.txt` plus the tools that test and check the code. To only run the notebooks, `requirements.txt` is enough.

Install `torch` first, from the CUDA index: on Windows, `pip install torch` without it gets the CPU-only build. For another system or CUDA version, take the command from [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

Check that PyTorch sees the GPU:

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It should print `True` and the name of your GPU.

Register the environment as a Jupyter kernel, so notebooks run in it and not in your global Python:

```bat
python -m ipykernel install --user --name=cuda --display-name "cuda-gpt"
```

Then open a notebook with `jupyter notebook bigram.ipynb`, or in VS Code, and pick `cuda-gpt` as the kernel. The first cell of `bigram.ipynb` should return `True`. If you move the repo folder, run the command again: the kernel stores the full path to the environment.

Run this once after cloning:

```bat
pre-commit install
```

It checks each commit with the hooks in [`.pre-commit-config.yaml`](.pre-commit-config.yaml). One of them, `nbstripout`, removes notebook outputs and details such as the Python version, but keeps the cell ids. If a hook changes a file, the commit stops: `git add` the file and commit again. Unlike a Git filter, the hook changes your own copy of the notebook too, so its outputs are gone after the commit.

If you set up this repo before it used pre-commit, turn off the old filter with `nbstripout --uninstall`.

### Data

`wizard_of_oz.txt` is in the repo, so there is nothing to download. It is [eBook 55 from Project Gutenberg](https://www.gutenberg.org/ebooks/55) (public domain) without the Gutenberg header and licence. It is UTF-8 with curly quotes, so open it with `encoding="utf-8"`.

#### OpenWebText

The bigger corpus is [OpenWebText](https://skylion007.github.io/OpenWebTextCorpus/), an open copy of the WebText data that GPT-2 was trained on. It holds the text of 8,013,769 English web pages that were linked from Reddit. Its authors license the packaging under CC0 but don't own the text itself. It is too big for the repo, so download it yourself:

| | |
| --- | --- |
| File | `openwebtext.tar.xz`, from [Zenodo](https://zenodo.org/records/3834942) |
| Download | 12,880,027,468 bytes (12.9 GB; Windows shows it as 12.0 GB) |
| Text inside | about 40 GB (the corpus page says 38 GB, counting the way Windows does) |
| MD5 | `de5b8055484816de0640e928cf81099d` |

The archive holds thousands of smaller `.xz` files, and those hold the text. The course used a Google Drive link on the corpus page; the page now links to [Hugging Face](https://huggingface.co/datasets/Skylion007/openwebtext) instead. That copy is in Parquet (80 files, 24.2 GB), which the next steps can't read, so use Zenodo.

Put the archive in `openwebtext/` in the repo folder. Git ignores that folder, so none of it can be committed by accident. Downloading in a browser works, or use Command Prompt:

```bat
mkdir openwebtext
curl -L -C - -o openwebtext\openwebtext.tar.xz https://zenodo.org/records/3834942/files/openwebtext.tar.xz
certutil -hashfile openwebtext\openwebtext.tar.xz MD5
```

If the download stops, run the `curl` line again: `-C -` carries on from where it left off. `certutil` should print the MD5 above.

Then unpack the archive. Windows 10 and 11 come with `tar`, so WinRAR (which the course uses) isn't needed:

```bat
tar -xf openwebtext\openwebtext.tar.xz -C openwebtext
```

This puts 20,610 smaller `.xz` files in `openwebtext\openwebtext\`, 12.9 GB in all; it took about a minute here. Each of them is itself a compressed archive of web pages, one `.txt` file per page.

Next, turn them into one training file, one validation file and the vocabulary:

```bat
python data_extract.py --sample-rate 0.01
python data_extract.py
```

The first line uses 1% of the `.xz` files, which is quick and enough to try everything out: it took 20 seconds here. The second uses all of them. It took 13 minutes here and wrote 35.8 GB of training text and 4.0 GB of validation text, all 8,013,769 pages, with 32,171 different characters. Either way the script writes three files to the repo folder, all ignored by git:

| File | What it holds |
| --- | --- |
| `output_train.txt` | The text of 90% of the `.xz` files |
| `output_val.txt` | The text of the other 10% |
| `vocab.txt` | Every character in the two files, one per line |

The list of `.xz` files is shuffled with a fixed seed before the split, so each run puts the same files in the same split. Four worker processes read the files (`--workers` changes that), and only the main process writes, so two pages are never mixed together. The course reads each `.xz` file as plain text, which also copies the archive's headers (file names and runs of null bytes) into the output: in `urlsf_subset00-100_data.xz`, 285,673 of the 2,580,480 bytes are null. `data_extract.py` takes the pages out of the archive instead. `python data_extract.py --help` lists the other options.

[openwebtext.ipynb](openwebtext.ipynb) checks the result: the sizes of the two files, the vocabulary, and batches read from disk.

To look for problems in the text itself, run:

```bat
python corpus_check.py
```

It reads 1,000 random chunks from each file, the way training does, and counts carriage returns and bytes that aren't UTF-8. Then it counts every character in the two files and lists the rarest ones in `vocab.txt`. Counting 40 GB took 3 minutes here with the default four worker processes (`--workers`); `--no-count` skips that part. The results are in [notes/runs.md](notes/runs.md#checking-the-openwebtext-files).

[Where pre-training data comes from](notes/pretraining-data.md) compares OpenWebText with what other models train on.

### Saved model

Running `gpt-v1.ipynb` trains the GPT and saves it to `model-01.pt` in the repo folder (about 86 MB with the notebook's settings). It saves every `eval_interval` steps, so a crash loses little, and when you interrupt it between updates. An interrupt during an optimizer update leaves the previous file in place. Restart the kernel and reload it before continuing. `best.pt` keeps the version with the lowest validation loss. Git ignores both files.

The next run loads `model-01.pt` if it is there, trains it for another `max_iters` steps and overwrites it, so you can train in several sessions. It scores both saved models on the same validation batches before choosing the better one. To start from scratch or change a setting such as `n_embd` or `final_norm`, move both `model-01.pt` and `best.pt` aside together. The notebook stops if only `best.pt` remains or the files belong to different runs. Older files lack run IDs, so check that they belong together.

Each file holds the weights (`state_dict`), the optimizer's state, the model's settings, the vocabulary, the number of steps trained and the lowest validation loss, written with `torch.save`. The course pickles the whole model object instead. That only loads where the same classes are defined and can break when they change, so moving the classes to another file would make old models unreadable. Weights and settings don't have that problem, and `torch.load(..., weights_only=True)` can open them without running any code from the file.

### Training from a terminal

`training.py` trains the same GPT on OpenWebText without Jupyter. It needs the three files from "OpenWebText" above:

```bat
python training.py -batch_size 32
```

`-batch_size` is the course's spelling; `-b` and `--batch-size` work too. It trains for `--max-iters` steps (200 by default), prints the losses every `--eval-interval` steps and saves the model to `model-owt.pt`. Like the notebook, the next run loads that file and carries on, and Ctrl+C saves before it stops. `--data-dir` points at the folder with the OpenWebText files if they aren't in the repo folder, and `--model` picks another file. `python training.py --help` lists every option.

The validation loss is measured on the same batches at every report and in every run with the same `--seed`, so two reports differ only because of training. With OpenWebText's 32,171 characters the model has 31,858,091 parameters, and `model-owt.pt` is about 383 MB, most of it the optimizer's state.

### Chatting with the model

`chatbot.py` loads `model-owt.pt` and finishes whatever you type:

```bat
python chatbot.py -batch_size 32
```

At `Prompt:`, type some text and press Enter. The model adds 150 characters (`--max-new-tokens`) and prints the prompt with them. Prompts longer than `block_size` work: the model only looks at the last 64 characters, but the whole prompt is kept. Stop with Ctrl+C, or Ctrl+Z then Enter.

Two flags change how it picks each character, as in "Temperature and top-k" in `gpt-v1.ipynb`:

```bat
python chatbot.py -batch_size 32 -temperature 0.8 -top_k 10
```

`-temperature` is a number above 0 (1.0 if you leave it out); lower picks likely characters more often. `-top_k` only lets the model pick from its k likeliest characters (all of them if you leave it out). `-batch_size` does nothing here, because the model answers one prompt at a time; it is accepted so that the course's command works. `--model` loads another file and `--seed` repeats the same answers.

The settings and the vocabulary come from the saved file, not from copies in the script, so they can't get out of step with the weights. The script turns dropout off (`model.eval()`) before generating.

After a 300-step run of `training.py`, expect made-up words with some real ones, like `the int tha she`; it takes much longer training to write sentences.

### Tests

With the environment active, run this from the repo folder:

```bat
python -m pytest
```

The tests cover the tokenizer, the batches (from memory and from a file on disk), `data_extract.py` (on a few tiny made-up archives), the model, the loss estimate, saving checkpoints, the charts and the command-line options. They run on the CPU in a few seconds.

These check the style, the types and the notebooks:

```bat
pre-commit run --all-files
mypy
```

GitHub Actions runs all of these for every pull request and every push to `main`, with the tests on both Windows and Linux ([`tests.yml`](.github/workflows/tests.yml)). Its machines have no GPU, so new tests must pick the device with `torch.cuda.is_available()` and keep models tiny.

## Files

| File | What it is for | Status |
| --- | --- | --- |
| `wizard_of_oz.txt` | The first training text | Done |
| `data.py` | The tokenizer, the training and validation split, `get_batch`, and reading `vocab.txt` and chunks of the big OpenWebText files | Done |
| `model.py` | The GPT and its settings (`GPTConfig`) | Done |
| `checkpoints.py` | Saves a checkpoint without ever leaving a half-written file | Done |
| `evaluate.py` | The loss estimate, the fixed validation batches and the loss history, shared by the notebooks and `training.py` | Done |
| `plots.py` | The loss curve, attention and gradient norm charts, shared by the notebooks | Done |
| `torch-examples.ipynb` | PyTorch warm-up | Done |
| `bigram.ipynb` | Tokenizer and bigram model | Done |
| `gpt-v1.ipynb` | Checks and trains the GPT | Done |
| `arg_parsing.py` | Example of reading options from the command line | Done |
| `data_extract.py` | Turns the OpenWebText archives into training and validation text | Done |
| `openwebtext.ipynb` | Checks the OpenWebText files, the vocabulary and the batches read from disk | Done |
| `training.py` | Trains the GPT on OpenWebText from the command line | Done |
| `corpus_check.py` | Looks for problems in the OpenWebText files | Done |
| `chatbot.py` | Type a prompt and the trained model finishes it | Done |
| `tests/` | The tests, run with pytest | Done |
| `notes/` | [Write-ups](notes/README.md) of the ideas behind the code | Done |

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
python -m pip install -r requirements.txt
```

In PowerShell, activate with `.\cuda\Scripts\Activate.ps1` instead. Windows blocks that script by default ("running scripts is disabled on this system"); if you see that error, use Command Prompt. The prompt starts with `(cuda)` once the environment is active.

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

Run these once after cloning, so notebook outputs are removed when you commit:

```bat
nbstripout --install
git config filter.nbstripout.clean "\"%CD:\=/%/cuda/Scripts/python.exe\" -m nbstripout --keep-id"
git config filter.nbstripout.extrakeys "metadata.language_info.codemirror_mode metadata.language_info.file_extension metadata.language_info.mimetype metadata.language_info.nbconvert_exporter metadata.language_info.pygments_lexer metadata.language_info.version"
```

Your copy of the notebook keeps its outputs; only the committed version loses them. The second command (for Command Prompt) keeps the cell ids. Without it, `nbstripout` renumbers them, and adding one cell changes the id of every cell after it. The third command drops the Python version and other details that Jupyter adds on every run. These settings live in `.git`, so every new clone needs them, and they store the path to the environment, so run them again if you move the repo folder.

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

[Where pre-training data comes from](notes/pretraining-data.md) compares OpenWebText with what other models train on.

### Saved model

Running `gpt-v1.ipynb` trains the GPT and saves it to `model-01.pt` in the repo folder (about 86 MB with the notebook's settings). It saves every `eval_iters` steps, so a crash loses little, and also when you stop it with the notebook's interrupt button (Ctrl+C in a terminal). `best.pt` keeps the version with the lowest validation loss. Git ignores both files.

The next run loads `model-01.pt` if it is there, trains it for another `max_iters` steps and overwrites it, so you can train in several sessions. After you stop a run, the next one carries on from the step it reached. To start from scratch, rename or delete `model-01.pt`; the new run then also replaces `best.pt`, so copy that first if you want to keep it. You also need to do that after changing a setting such as `n_embd` or `final_norm`: the notebook stops with an error if the file's settings don't match.

Each file holds the weights (`state_dict`), the optimizer's state, the model's settings, the vocabulary, the number of steps trained and the lowest validation loss, written with `torch.save`. The course pickles the whole model object instead. That only loads where the same classes are defined and can break when they change, so moving the classes to another file would make old models unreadable. Weights and settings don't have that problem, and `torch.load(..., weights_only=True)` can open them without running any code from the file.

The other training steps and the chat steps go here as they are built.

### Tests

With the environment active, run this from the repo folder:

```bat
python -m pytest
```

The tests cover the tokenizer, `get_batch`, saving checkpoints and the charts. They run on the CPU in a few seconds.

GitHub Actions runs them too, on every push and pull request ([`tests.yml`](.github/workflows/tests.yml)). Its machines have no GPU, so new tests must pick the device with `torch.cuda.is_available()` and keep models tiny.

## Planned files

| File | What it is for |
| --- | --- |
| `wizard_of_oz.txt` | The first training text |
| `data.py` | The tokenizer and `get_batch`, shared by the notebooks |
| `checkpoints.py` | Saves the model safely during training, shared by the notebooks |
| `plots.py` | The loss curve and attention charts, shared by the notebooks |
| `torch-examples.ipynb` | PyTorch warm-up |
| `bigram.ipynb` | Tokenizer and bigram model |
| `gpt-v1.ipynb` | The GPT model |
| `data-extract.py` | Turns the OpenWebText archives into training and validation text |
| `training.py` | Trains the GPT from the command line |
| `chatbot.py` | Prompt and completion loop |
| `tests/` | The tests, run with pytest |
| `notes/` | [Write-ups](notes/README.md) of the ideas behind the code |

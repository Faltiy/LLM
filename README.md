# LLM from scratch

A small GPT-style language model built from scratch in Python and PyTorch. It starts with a character-level bigram model trained on *The Wizard of Oz*, grows into a transformer, and then trains on OpenWebText. It follows the freeCodeCamp course [Create a Large Language Model from Scratch with Python](https://www.youtube.com/watch?v=UU1WVnMk4E8) by Elliot Arledge ([course code](https://github.com/Infatoshi/fcc-intro-to-llms)).

The work is split into [issues](https://github.com/Faltiy/LLM/issues), grouped by section of the course.

## Run it

Nothing to run yet. The setup, data, training and chat steps go here as they are built.

## Planned files

| File | What it is for |
| --- | --- |
| `wizard_of_oz.txt` | The first training text |
| `torch-examples.ipynb` | PyTorch warm-up |
| `bigram.ipynb` | Tokenizer and bigram model |
| `gpt-v1.ipynb` | The GPT model |
| `data-extract.py` | Turns the OpenWebText archives into training and validation text |
| `training.py` | Trains the GPT from the command line |
| `chatbot.py` | Prompt and completion loop |
| `notes/` | [Write-ups](notes/README.md) of the ideas behind the code |

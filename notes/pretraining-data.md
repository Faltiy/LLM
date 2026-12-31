# Where pre-training data comes from

A language model learns whatever its training text contains, so the choice of text matters as much as the model. This note lists the usual sources, and where OpenWebText, the corpus we use after *The Wizard of Oz*, sits among them.

Unless another source is linked, the facts come from sections III-B and IV-A of [A Survey of Large Language Models](https://arxiv.org/abs/2303.18223) (Zhao and others), one of [the course's three papers](papers.md). The survey is updated now and then; this was read on 30 December 2026.

## The sources

| Kind | Examples | Good for | Watch out for |
| --- | --- | --- | --- |
| Web pages | Common Crawl, and cleaned subsets of it such as C4 and RefinedWeb; WebText and OpenWebText | Sheer amount, and variety | Spam and other low-quality text, so it needs filtering |
| Books | BookCorpus, Project Gutenberg | Long, well-edited text | Not everything is public: Books1 and Books2, used for GPT-3, were never released |
| Academic papers | arXiv, S2ORC | Science and maths | Formulas and symbols need special handling |
| Wikipedia | Wikipedia | Facts, in a clear style and many languages | One style of writing only |
| Code | GitHub, StackOverflow, The Stack | Writing programs | Licences: the usual sources are open-source code |
| Mixtures | The Pile, ROOTS, Dolma | Several of the above, already combined | |

*The Wizard of Oz* is in the second row: our copy is from Project Gutenberg.

## How big they are

From the survey's table II, with our book added:

| Corpus | Size | Made from |
| --- | --- | --- |
| *The Wizard of Oz* | 217 KB | one book |
| BookCorpus | 5 GB | books |
| Wikipedia | 21 GB | Wikipedia |
| **OpenWebText** | **38 GB** | **pages linked from Reddit** |
| CC-News | 78 GB | Common Crawl |
| C4 | 800 GB | Common Crawl |
| The Pile | 800 GB | 22 smaller sets |
| ROOTS | 1.6 TB | smaller sets in 59 languages |

Common Crawl itself is measured in petabytes, which is why people train on subsets of it.

So OpenWebText is small for a real model, but about 190,000 times the size of our book. One training step in `gpt-v1.ipynb` reads `batch_size * block_size = 128 * 64 = 8,192` characters. At that rate, 1,000 steps read as many characters as going through the book's training split 48 times. For OpenWebText, going through a 90% training split once would take about 4.5 million steps (counting one byte as one character, which is close for English). The model will never see most of it, and it can't overfit by memorising it the way it does with [the book](runs.md).

## Real models mix sources

Big models rarely use one source. The survey gives LLaMA's mix as:

| Source | Share |
| --- | --- |
| Web pages | over 80% |
| Code and question sites (GitHub, StackExchange) | 6.5% |
| Books | 4.5% |
| arXiv papers | 2.5% |

The mix shapes what the model is good at: CodeGen, a model for writing programs, was given far more code. Ours will only have seen web pages, so expect it to write like a web page.

## Cleaning

Raw text goes through a few steps before training. [OpenWebText's authors](https://skylion007.github.io/OpenWebTextCorpus/) did the first two for us:

| Step | Why | In OpenWebText |
| --- | --- | --- |
| Filter | Remove spam, broken pages and unwanted languages | Pages that aren't English, and pages under 128 tokens, were removed |
| Remove duplicates | Repeated text makes the model less varied and can make training unstable. A copy in both splits also makes the validation loss look better than it is | Near-copies were removed by comparing 5-word pieces of the pages |
| Remove personal details | Names, addresses and phone numbers can be repeated by the model | Not mentioned, so assume they are still there |
| Tokenize | Turn the text into ids | Left to us ([#52](https://github.com/Faltiy/LLM/issues/52)) |

[#80](https://github.com/Faltiy/LLM/issues/80) checks what is left after that.

The README says [where to download OpenWebText](../README.md#openwebtext) and how big it is. [Finding models and data on Hugging Face](hugging-face.md) covers looking for other datasets.

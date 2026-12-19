# Arabic Dialect-to-MSA Rewriting

An academic NLP project to rewrite Arabic dialect sentences into Modern Standard Arabic (MSA) using a decoder-only language model adapted with supervised fine-tuning (SFT).

## Project Status

The EDA is organized in `notebooks/01_eda.ipynb` and describes the approved Corpus-6 scope without modifying the source archive or creating processed datasets. Dataset preparation, model selection, training, inference, and evaluation have not yet been implemented. No model results are reported here.

## Planned Work

- Explore the MADAR parallel corpus and document verified dataset properties.
- Use the corpus's official training, development, and test splits, and align translations by sentence ID.
- Clean and prepare the data without including test examples in training or model selection.
- Compare an identity baseline and an unadapted zero-shot decoder-only model with an SFT model.
- Evaluate with sacreBLEU (including its signature), chrF++, BERTScore, and copy rate, including per-dialect results.
- Analyze errors and document the experiments so they can be reproduced.

## Data and Model Files

Obtain MADAR from its official source and follow its license and usage conditions. Keep raw corpus files, downloaded archives, model checkpoints, and credentials out of Git. The repository's `.gitignore` is intended to exclude common versions of these files; verify `git status` before committing.

## Reproducibility

As the pipeline is implemented, record the data source and split, preprocessing choices, model and tokenizer identifiers, software versions, random seeds, training configuration, prompt and generation settings, evaluation package versions, metric signatures, and hardware. Report only results produced by the documented experiments.

## Current Files

- `notebooks/01_eda.ipynb`: focused exploratory analysis for Beirut, Cairo, Doha, Rabat, and Tunis.
- `notebooks/02_dataset_preparation.ipynb`: reserved for the next phase; no preprocessing is implemented.
- `Arabic_Dialect_to_MSA.ipynb`: original combined notebook preserved during the transition to the staged structure.
- `AGENTS.md`: project-specific development and data-handling guidance.
- `.gitignore`: exclusions for private data, large artifacts, credentials, and temporary files.
- `README.md`: project overview, current status, planned work, data-handling notes, and reproducibility guidance.
# Arabic Dialect-to-MSA Rewriting

This academic NLP project studies how well one causal decoder-only language model can rewrite five Arabic dialects into Modern Standard Arabic (MSA). Stages 01–05 are complete through a **preliminary zero-shot evaluation**. Supervised fine-tuning has not started.

## Data and notebooks

The project uses MADAR Parallel Corpora v1.1, Corpus-6. Cairo (CAI), Beirut (BEI), Doha (DOH), Rabat (RAB) and Tunis (TUN) share an MSA reference for each sentence ID.

| Completed stage | What the notebook demonstrates |
|---|---|
| [01 · Exploratory analysis](notebooks/01_eda.ipynb) | File structure, quality, text lengths, Unicode and cross-partition overlap |
| [02 · Dataset preparation](notebooks/02_dataset_preparation.ipynb) | Joining by string `sentID.BTEC`, checking official labels and validating exported JSONL |
| [03 · Preprocessing](notebooks/03_preprocessing.ipynb) | Text changes and preservation of IDs, dialects, splits and record counts |
| [04 · Tokenization](notebooks/04_tokenization.ipynb) | Tokenizer efficiency, sequence lengths and truncation risk |
| [05 · Baseline model](notebooks/05_baseline_model.ipynb) | Executed Colab experiment with saved scores and comparison plots |

Each ID occurs once per dialect. The original split label remains in every record. All three compound labels beginning with `corpus-6-test-corpus-26-` belong to the **Corpus-6 test partition**, including the one ending in `train`.

| Partition | Official label | Shared IDs | Pairs per dialect | Total pairs |
|---|---|---:|---:|---:|
| Train | `corpus-6-train` | 9,000 | 9,000 | 45,000 |
| Development | `corpus-6-dev` | 1,000 | 1,000 | 5,000 |
| Test | Three compound test labels | 2,000 | 2,000 | 10,000 |
| Total | | 12,000 | 12,000 | 60,000 |

No sentence IDs cross partitions. Some exact strings recur under different IDs. Training shares 205 distinct source strings and 23 MSA strings with development or test.

Stage 03 applies NFC, replaces non-breaking spaces, removes U+200E, collapses repeated whitespace and trims the edges of both texts. It retains diacritics, tatweel, punctuation and duplicate sentences. Of 60,000 pairs, 227 source fields and 65 target fields changed. Shared targets count once per pair.

## Model and sequence length

[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) is the primary candidate. The [Jais 1.3B Chat](https://huggingface.co/inception42/jais-family-1p3b-chat) tokenizer request returned HTTP 401, so the comparison is incomplete.

Tokenizer efficiency uses the first 100 distinct training IDs across all five dialects and MSA. Sequence-length analysis covers all 60,000 pairs. For the provisional prompt-plus-response format, training P95 was 83 tokens and the maximum was 254. **256 tokens** was the smallest tested limit covering training. Recheck it on training data with the final SFT template. The baseline's official chat template includes a default system message omitted from the provisional measurement.

## Preliminary baseline results

The experiment sampled 20 shared IDs from sorted official test IDs with seed 42. Each system received the same 100 records, 20 per dialect. The five versions of each ID share a reference. **Only 20 of the 2,000 test IDs were evaluated. Full-test performance remains unknown.** Do not use this sample for prompt selection, tuning or model selection.

Identity copies the source. Frozen Qwen uses its official chat template with the instruction “أعد صياغة الجملة التالية بالعربية الفصحى.” and the source. Decoding is greedy with one beam, no sampling, batch size 8, no input truncation and at most 128 new tokens.

| Baseline | Dialect | N | BLEU | chrF | chrF++ | ROUGE-L F1 | Copy % |
|---|---|---:|---:|---:|---:|---:|---:|
| Identity | Overall | 100 | 1.27 | 22.43 | 19.42 | 8.29 | 100.00 |
| Identity | CAI | 20 | 2.48 | 27.48 | 24.07 | 16.34 | 100.00 |
| Identity | BEI | 20 | 1.27 | 20.76 | 17.92 | 9.52 | 100.00 |
| Identity | DOH | 20 | 2.10 | 22.71 | 19.77 | 6.91 | 100.00 |
| Identity | RAB | 20 | 1.89 | 20.42 | 17.58 | 3.13 | 100.00 |
| Identity | TUN | 20 | 1.60 | 20.73 | 17.67 | 5.55 | 100.00 |
| Qwen | Overall | 100 | 1.67 | 21.64 | 19.04 | 9.56 | 4.00 |
| Qwen | CAI | 20 | 2.26 | 25.19 | 22.49 | 12.67 | 0.00 |
| Qwen | BEI | 20 | 1.17 | 20.26 | 17.57 | 7.16 | 5.00 |
| Qwen | DOH | 20 | 1.62 | 20.86 | 18.50 | 9.82 | 5.00 |
| Qwen | RAB | 20 | 4.07 | 22.27 | 20.05 | 10.66 | 0.00 |
| Qwen | TUN | 20 | 0.54 | 19.38 | 16.31 | 7.46 | 10.00 |

Qwen improved overall BLEU and ROUGE-L on this sample. Identity scored higher on chrF and chrF++. Qwen copied fewer inputs, but changing an input does not establish that the rewrite is correct.

Scores use SacreBLEU 2.5.1 with one reference, mixed case, BLEU tokenizer `13a` and exponential smoothing. chrF uses character orders through 6, and chrF++ adds word orders through 2. ROUGE-L is mean whitespace-token F1 multiplied by 100. Copy rate is the percentage of predictions exactly equal to the source. Overall scores are calculated on all sampled pairs. The notebook and local `run.json` record the metric signatures.

## Reproducing the completed stages

1. Obtain MADAR from its official provider under the applicable license. Place `MADAR.Parallel-Corpora-Public-Version1.1-25MAR2021.zip` in `data/raw/`. Keep the entire `data/` directory private, including predictions and references.
2. Run 01–04 in order from the project root or `notebooks/`. The recorded local environment used Python 3.14.2, pandas 3.1.2, Matplotlib 3.11.2 and tokenizers 1.0.0. Stage 02 writes `train.jsonl`, `dev.jsonl` and `test.jsonl` under `data/processed/`. Stage 03 writes separate copies under `data/preprocessed/`. Stage 04 uses tokenizer files only.
3. For Stage 05 use a Colab GPU. Place the private preprocessed test file at `MyDrive/Arabic_Dialect_MSA/data/preprocessed/test.jsonl`. Review the saved outputs before rerunning. The export cell writes to `MyDrive/Arabic_Dialect_MSA/results/baseline/qwen-seed-42/` and can overwrite an existing run. Preserve the original run separately. Keep `SHOW_PRIVATE_EXAMPLES = False` in shared copies.
4. Run the notebook in order, authorizing Drive access when prompted. Compare `metrics.csv`, `predictions.jsonl` and `run.json` locally. Check the test checksum, model revision and software versions before comparing runs.

The recorded run used revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, Transformers 4.57.3, PyTorch 2.14.1+cu130, tokenizers 0.22.2 and rouge-score 0.1.2. Colab reported a Tesla T4 and `torch.bfloat16` model dtype. This records the run configuration without establishing native hardware support.

## Planned work

- **06 · Supervised fine-tuning.** Validate the chat template and target-only loss masking. Train one shared model on train and select settings on development data.
- **07 · Inference.** Generate rewrites with the selected checkpoint under comparable decoding conditions.
- **08 · Evaluation.** Evaluate all systems on the full held-out test set, including per-dialect scores and BERTScore.
- **09 · Error analysis.** Review meaning preservation, dialect-specific errors, copying and fluency.

## Corpus citation

Bouamor et al. (2018). *The MADAR Arabic Dialect Corpus and Lexicon*. LREC 2018.

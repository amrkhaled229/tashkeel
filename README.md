# Tashkeel: Arabic diacritization, small model vs big API

> **Status: work in progress.** Step 1 is done: data, tested metrics and trivial baselines. Every number below comes from files in [`results/`](results/) that you can regenerate here.

Most written Arabic leaves out the short vowels (*tashkeel*), so the same letters can be read several ways. Text-to-speech, language learners and search all need the vowels restored.

General-purpose LLMs can do this, but they are slow, expensive and often change the letters while adding the vowels. This project trains small, specialised diacritizers, benchmarks them against LLM APIs on **accuracy, latency and cost**, and serves the best one as a cheap CPU API on **Google Cloud Run**.

## Results so far

<!-- results:start -->
**Fadel/Tashkeela test set (Classical Arabic)**, 2,500 lines

| System | DER | WER | DER no CE | WER no CE | Text kept |
|---|---:|---:|---:|---:|---:|
| R0 · no diacritics | 82.19 | 99.52 | 83.28 | 98.89 | 100.0% |
| R1 · most frequent form per word | 10.28 | 24.21 | 7.07 | 10.01 | 100.0% |

**WikiNews-2014 (Modern Standard Arabic)**, 393 lines

| System | DER | WER | DER no CE | WER no CE | Text kept |
|---|---:|---:|---:|---:|---:|
| R0 · no diacritics | 76.80 | 99.96 | 76.10 | 99.66 | 100.0% |
| R1 · most frequent form per word | 37.34 | 57.82 | 34.72 | 41.05 | 100.0% |

DER and WER are percentages (lower is better), counted on Arabic letters with
Fadel et al.'s metric, including letters whose correct diacritic is none.
"No CE" leaves out the case ending (the last letter of each word). Outputs
that change the text are scored strictly: changed or missing words count as
all wrong. "Text kept" is the share of output lines that equal the input once
diacritics are removed.

**Data**

| Split | Style | Lines | Words | Letters with a diacritic | Lines sharing an 8-gram with train |
|---|---|---:|---:|---:|---:|
| fadel_train | CA | 50,000 | 2,103,156 | 82.2% | — |
| fadel_val | CA | 2,500 | 102,479 | 82.2% | — |
| fadel_test | CA | 2,500 | 107,291 | 82.2% | 10.0% |
| wikinews2014 | MSA | 393 | 16,208 | 76.8% | 0.0% |
<!-- results:end -->

The metric code reproduces the DER/WER tables Fadel et al. published for Shakkala, Farasa and MADAMIRA exactly from their output files ([tests](tests/test_reproduce_fadel.py)).

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). Data is downloaded from its original repositories at pinned commits and checked against SHA-256s in [`configs/data.yaml`](configs/data.yaml); nothing is re-hosted here.

```bash
uv sync --frozen                    # Python 3.12 and pinned dependencies
uv run tashkeel data download       # Fadel/Tashkeela split and WikiNews-2014
uv run tashkeel baseline r0         # one command per row
uv run tashkeel baseline r1
uv run tashkeel tables              # regenerate the tables above from results/
uv run pytest                       # metric tests, incl. the published-table checks
```

## Data

| Data | Used for | Terms |
|---|---|---|
| [Fadel et al. 2019](https://github.com/AliOsm/arabic-text-diacritization) split of [Tashkeela](https://sourceforge.net/projects/tashkeela/) | Training, validation, Classical Arabic test | Repo MIT; Tashkeela GPLv2 |
| [WikiNews-2014](https://github.com/qcri/advancing-arabic-diacritization) (Darwish et al. 2017) | Modern Standard Arabic test only | Text from Wikinews (CC BY 2.5) |

## The model ladder (same test sets for all)

1. Trivial baselines: no diacritics; most-frequent diacritization per word
2. Character-level BiLSTM
3. A fine-tuned pretrained Arabic model
4. A LoRA-tuned small open decoder model (text-to-text)
5. LLM APIs, zero-shot and few-shot

## Metrics

- **DER** and **WER**, each with and without case endings, on standard published splits so the results are comparable with prior work
- **Text preservation:** the share of outputs whose base letters exactly match the input
- **p50/p95 latency** (warm and cold start) and **cost per 1,000 sentences**, plus the break-even traffic level against an API

## Serving

- FastAPI service: `/diacritize` (single and batch), `/health`, Prometheus-style `/metrics`
- Docker image, quantised CPU inference, deployed to Cloud Run (scale to zero)
- GitHub Actions: tests → build → image scan → Artifact Registry → Cloud Run, using Workload Identity Federation (no stored keys)
- Structured logs, with no raw input text by default

## Roadmap

- [x] Data loaders, metric code with tests, trivial baselines
- [ ] BiLSTM and fine-tuned pretrained model
- [ ] LLM API baselines and the cost/latency harness
- [ ] Cloud Run service with CI/CD
- [ ] LoRA small-model run
- [ ] Model card on Hugging Face, live demo and a write-up
- [ ] Stretch: a hand-verified dialectal test set

## Author

Amr Khaled Osman · [github.com/amrkhaled229](https://github.com/amrkhaled229)

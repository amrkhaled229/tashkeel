# Tashkeel: Arabic diacritization, small model vs big API

> **Status: work in progress. Design stage.** No results yet. Every number in this repo will come from runs you can reproduce here.

Most written Arabic leaves out the short vowels (*tashkeel*), so the same letters can be read several ways. Text-to-speech, language learners and search all need the vowels restored.

General-purpose LLMs can do this, but they are slow, expensive and often change the letters while adding the vowels. This project trains small, specialised diacritizers, benchmarks them against LLM APIs on **accuracy, latency and cost**, and serves the best one as a cheap CPU API on **Google Cloud Run**.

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

- [ ] Data loaders, metric code with tests, trivial baselines
- [ ] BiLSTM and fine-tuned pretrained model
- [ ] LLM API baselines and the cost/latency harness
- [ ] Cloud Run service with CI/CD
- [ ] LoRA small-model run
- [ ] Model card on Hugging Face, live demo and a write-up
- [ ] Stretch: a hand-verified dialectal test set

## Author

Amr Khaled Osman · [github.com/amrkhaled229](https://github.com/amrkhaled229)

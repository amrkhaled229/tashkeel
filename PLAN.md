# PLAN.md: Tashkeel, a small model vs a big API

*Written 3 Dec 2026. Every price, limit and licence below was checked on its source that day, and the link is given. Treat them as snapshots and re-check before spending decisions.*

## 0. Context and constraints

- **Goal:** **train, measure and serve** a small diacritization model in public, and make the accuracy/latency/cost call against Gemini.
- **Hard rule: $0 spend.** Every component runs on a free tier, with guardrails (§9.4). The Gemini runs use the **free tier**. The cost model uses **list prices** to say what the API *would* cost.
- **Decisions already made (3 Dec):** standard MVP; public Cloud Run endpoint with a billing kill switch; spend must stay at $0, so everything stays inside the Always Free limits; I chose the datasets (§4).
- **Honest expectation:** recent papers show frontier LLMs are strong at diacritizing modern news-style MSA (see §2.3). The likely story is: *the small model wins on Classical Arabic, cost, latency and text preservation, and is close to or behind Gemini on MSA accuracy.* The plan is built to report either outcome cleanly.

## 1. Scope

### MVP: public by **Sun 21 Feb 2027**
| Area | In the MVP |
|---|---|
| Test sets | Fadel/Tashkeela test (Classical Arabic, CA) and WikiNews-2014 (MSA). Both use the standard published splits |
| Ladder | R0 no diacritics · R1 most-frequent per word · R2 char BiLSTM · R3 CAMeLBERT-mix + char head · R5 Gemini 3.8 Flash and 3.5 Flash-Lite, zero-shot and 5-shot |
| Metrics | DER and WER, each with and without case endings · text-preservation rate · paired bootstrap CIs · error buckets |
| Trade-off | p50/p95 latency (warm and cold), cost per 1k lines, break-even traffic |
| Serving | FastAPI + ONNX Runtime int8 on Cloud Run (scale to zero, max 1 instance), CI/CD with WIF, Trivy scan, JSON logs, `/metrics` |
| Public | README trade-off table, HF model card, HF Space demo, CI badge, write-up |

**First checkpoint, Sun 10 Jan:** metrics (tested against published numbers), trivial baselines, first BiLSTM numbers.

### Stretch: March, in this order
- **S1:** LoRA decoder (Qwen3-1.7B).
- **S2:** extra MSA test sets (WikiNews-2024 multi-reference, the CATT benchmark), and CATT run as an external system.
- **S3:** Egyptian dialect test set, 150–200 sentences diacritized by hand.
- **S4:** a second API, only if it has a free tier (see the open questions).
- **S5:** more training data: Tashkeela's MSA portion, and Fadel's extra 533K CA lines.

### What I cut first, if behind
1. S4, then S3, S2, S5 and S1.
2. Inside the MVP:
   - The demo's live Cloud Run call becomes static examples.
   - The 5-shot Gemini configs go to the Fadel subset only.
   - The R3 rung (CAMeLBERT) goes, which leaves the lean MVP: BiLSTM vs Gemini.

**Never cut:** the tested metrics, the standard splits, the preservation rate, the cost/latency table, CI/CD.

## 2. Related work and published scores

### 2.1 Fadel/Tashkeela test set (CA)
All numbers use Fadel's metric, including "no diacritic" positions. Each cell is DER / WER.

| System | With case ending | Without case ending | Source |
|---|---|---|---|
| Mishkal (rule-based) | 16.09 / 39.78 | 13.78 / 26.42 | [Fadel 2019a, Tab. VII–VIII](https://arxiv.org/abs/1905.01965) |
| Shakkala (Barqawi 2017) | 3.73 / 11.19 | 2.88 / 6.53 | same |
| Fadel BNG RNN, **50K train only** (closest to our setup) | 2.60 / 7.69 | 2.11 / 4.57 | [Fadel 2019b, Tab. 4](https://arxiv.org/abs/1911.03531) |
| Fadel BNG RNN, + 533K extra lines | **1.69 / 5.09** | **1.34 / 2.91** | same |
| D3 (AlKhamiss 2020)ᵃ | 1.83 / 5.34 | 1.48 / 3.11 | as cited in [Sadeed](https://arxiv.org/abs/2504.21635) |
| PTCAD, BERT token classificationᵃ | 1.1 / 4.19 | — | as cited in Sadeed; [paper](https://arxiv.org/abs/2401.04848) |
| Sadeed (Kuwain 1.5B decoder)ᵃ | 1.68 / 4.49 | 0.79 / 1.83 | [Sadeed](https://arxiv.org/abs/2504.21635) |

ᵃ Secondary or partly extracted numbers. Verify them against the PDFs in M1 before printing them in the README.

### 2.2 WikiNews-2014 (MSA)
Scorers differ between papers, so rows are only comparable within the same scorer.

| System | DER | WER | Scorer and source |
|---|---|---|---|
| QCRI BiLSTM, trained on *licensed commercial* data | 0.93 | 3.61 | QCRI, single reference. [Mohamed & Mubarak, EMNLP 2025, Tab. 6](https://aclanthology.org/2025.emnlp-main.846/) |
| Mubarak 2019 seq2seq | 1.21 | 4.49 | same table |
| Farasa | 3.06 | 11.50 | same table |
| **GPT-4o** | 3.31 | 8.55 | same table. It took 269 s for the whole set vs 3.3 s for the char BiLSTM (Tab. 8) |
| CATT encoder-decoder | 5.96 (CE) / 3.63 (no CE) | 20.06 / 11.31 | CATT scorer. [CATT, Tab. 5](https://arxiv.org/abs/2407.03236) |

### 2.3 LLMs as diacritizers (why the honest framing matters)
- **[SadeedDiac-25](https://huggingface.co/datasets/Misraj/SadeedDiac-25)** (DER / WER with case endings): Claude 3.7 Sonnet 1.39 / 4.67, Gemini 2.0 Flash 3.19 / 7.99, GPT-4 3.86 / 5.27. The fine-tuned Sadeed scored 7.29 / 13.74.
- **[LREC 2026, "Are LLMs Good Text Diacritizers?"](https://aclanthology.org/2026.lrec-1.40/)** (Toyin, Magdy, Aldarmaki, MBZUAI), Arabic CER:
  - Large LLMs: 2.0–5.8%.
  - Specialised models: CATT 10.3%, Shakkelha 11.5%.
  - The paper also measures "hallucination" as WER on the undiacritized text.
- **[CATT benchmark](https://github.com/abjadai/catt)** (DER with case endings): GPT-4-turbo 9.52 vs CATT 8.62.

### 2.4 What this project adds
1. **Current Gemini models** (3.8 Flash, 3.5 Flash-Lite) on **both** standard benchmarks, scored with Fadel's metric, with CA and MSA reported separately.
2. **A cost and latency comparison for a model you serve yourself:** cost per 1k lines at list prices, p50/p95 latency warm and cold, and break-even traffic. No paper above reports these.
3. **A sentence-level text-preservation rate with a strict scoring policy, for every rung.** Prior work counts hallucinated words; this adds a pass/fail per sentence plus a strict score.
4. **(Stretch) Egyptian dialect results,** showing where every system breaks.

## 3. Architecture

```mermaid
flowchart LR
  subgraph DATA["Data (download scripts, pinned commits, SHA-256)"]
    F["Fadel/Tashkeela split<br/>(CA, train/val/test)"]
    W["WikiNews-2014<br/>(MSA, test only)"]
  end
  F --> N["normalize · dedupe vs tests · loaders"]
  W --> N
  N --> T["Training on Kaggle T4 (Colab backup)<br/>BiLSTM · CAMeLBERT-char · Qwen3 LoRA (stretch)"]
  T --> H[("Hugging Face Hub<br/>weights + model card")]
  H --> X["Export to ONNX + int8 dynamic quant<br/>parity test vs PyTorch"]
  X --> C["Docker image<br/>FastAPI + onnxruntime, no torch"]
  C -->|"GitHub Actions: lint, test, build,<br/>Trivy, WIF auth"| AR[("Artifact Registry<br/>us-central1")]
  AR --> CR["Cloud Run<br/>min 0 / max 1, 1 vCPU"]
  CR --> LG["Cloud Logging (JSON)<br/>+ Prometheus /metrics"]
  CR --> DM["HF Space demo"]
  GM["Gemini API, free tier<br/>(project with NO billing)"] --> BH
  N --> BH["Benchmark harness<br/>accuracy · preservation · latency · cost"]
  CR --> BH
  BH --> R[("results/*.json")]
  R --> RM["README tables + write-up"]
  BG["Budget $1 → Pub/Sub → kill-switch function"] -.-> CR
```

## 4. Data plan

### 4.1 Sources (I chose these as you asked)
| Source | Licence / terms | Use | What we release | Size |
|---|---|---|---|---|
| [Tashkeela](https://sourceforge.net/projects/tashkeela/) (Zerrouki & Balla 2017) | GPLv2 (SourceForge listing) | Upstream of the training data | Nothing re-hosted | 75M words, 97 books. MSA ≈ 1.2% of words |
| [Fadel cleaned split](https://github.com/AliOsm/arabic-text-diacritization) | Repo MIT; data derived from GPLv2 Tashkeela | **Train, val and CA test** | A download script plus checksums | 50,000 / 2,500 / 2,500 lines; 2.10M / 102K / 107K words. CA and Quran only |
| WikiNews-2014 ([Darwish et al. 2017](https://aclanthology.org/W17-1302/)): [Farasa repo](https://github.com/kdarwish/Farasa) `WikiNewsTruth.txt`, [QCRI repo](https://github.com/qcri/advancing-arabic-diacritization) single-reference file | Farasa: "Feel free to copy and distribute the files". Text from Wikinews ([CC BY 2.5 for 2005–2024](https://en.wikinews.org/wiki/Wikinews:Copyright)) | **MSA test** | A download script; attribution in the README | 70 articles, 18,300 words, about 400 lines |
| [WikiNews-2024](https://github.com/qcri/advancing-arabic-diacritization) (S2) | No licence file; the repo says "publicly shareable" | Evaluation only | Nothing | 35 articles, about 10K words |
| [CATT benchmark](https://github.com/abjadai/catt) (S2) | Repo Apache-2.0; no separate data licence | Evaluation only | Nothing | 742 news sentences |
| Egyptian set (S3) | Your own sentences (CC BY 4.0), or [arz.wikipedia](https://arz.wikipedia.org) (CC BY-SA 4.0) | Dialect test | **Yes**, the full set | 150–200 sentences |

**Not used, and why:**
- **SadeedDiac-25:** CC BY-NC-SA. Its CA half is a subset of Fadel's test set, and its references were first drafted by an LLM, which biases it toward LLMs. I cite its numbers only.
- **Sadeed_Tashkeela:** gated, "research purposes only", and asks for a company and job title.
- **QCRI 5M-word silver Wikipedia corpus:** no licence file, and its labels were made by another model.

### 4.2 Splits and hygiene
- Use Fadel's `train.txt` / `val.txt` / `test.txt` unchanged. WikiNews-2014 is a test set only and is never tuned on.
- **Classical vs MSA:** Fadel's test is CA (and Quran), WikiNews is MSA. Expect a big gap: Fadel's own RNN scored DER 1.99 on CA vs 8.05 on MSA ([1911.03531, Tab. 7](https://arxiv.org/abs/1911.03531)).
- **Deduplication:** check training lines against every test set (exact match and 8-gram overlap) and report the overlap.
- **Gemini 5-shot examples:** 5 fixed lines from the training set (seed 42).
- **Quota fallback:** if the free Gemini quota is too low for the full CA test, Gemini runs on a seeded 500-line subset of it, and **every system is also reported on that subset**. The key comparison always uses identical lines.
- **Getting a decent MSA test set legally:** WikiNews-2014 is the standard one and is legally clean. For more, use WikiNews-2024 and the CATT benchmark for evaluation only (S2). For data you can release, hand-diacritize CC BY-SA Wikipedia sentences without a model pre-draft, so the set is not biased toward any system.

### 4.3 What we release
- Code: MIT.
- Model weights: licence is an open question.
- Metrics and per-line scores keyed by line ID, with no text.
- The dialect set.
- Download scripts in place of the data itself.

## 5. Model choices

| Rung | Choice | One-line reason | Link |
|---|---|---|---|
| R0 | No diacritics | The floor: DER equals the share of letters that carry a diacritic | — |
| R1 | Most frequent diacritized form per word in train; unseen words fall back to R0 | Shows how much of the task is lookup and how much needs context | — |
| R2 | Char BiLSTM: embedding 128, 3 BiLSTM layers × 256 per direction, dropout 0.25, 15-class softmax. Training lines split on punctuation, ≤ 500 chars | Classic strong baseline and cheap on CPU. A BiLSTM is the current state of the art on WikiNews | [Fadel 2019b](https://arxiv.org/abs/1911.03531), [QCRI 2025](https://aclanthology.org/2025.emnlp-main.846/) |
| R3 | [CAMeLBERT-mix](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix) (Apache-2.0, about 110M params) + char head: each subword state is copied to its characters, joined with a char embedding, then a 1-layer BiLSTM, then 15 classes | Pretrained context helps case endings. The "mix" version covers MSA, CA and dialects. Token-classification precedent: [PTCAD](https://arxiv.org/abs/2401.04848). Exports well to ONNX int8 | HF link |
| R4 (S1) | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0; Arabic incl. Egyptian is listed in the [Qwen3 release](https://qwenlm.github.io/blog/qwen3/)). QLoRA r=16, α=32, all linear layers; 20K training lines, 1 epoch | The text-to-text rung, like Sadeed, but on one free T4. A standard QLoRA recipe | HF link |
| R5 | `gemini-3.8-flash` (thinking `low`, its minimum) and `gemini-3.5-flash-lite` (thinking `minimal`). Temperature 0, structured JSON output, 20 lines per request | Two price points of the current API. Free tier for the runs, list price for the cost model | [pricing](https://ai.google.dev/gemini-api/docs/pricing), [thinking](https://ai.google.dev/gemini-api/docs/thinking) |

**Rejected:**
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B): multimodal architecture, which adds friction.
- [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B): 5.1B parameters including embeddings, tight for a T4.
- [Jais-family-1p3b](https://huggingface.co/inception42/jais-family-1p3b): gated and needs custom code. It is the fallback if Qwen's Arabic tokenization proves too inefficient.
- [CANINE-c](https://huggingface.co/google/canine-c): weak on Arabic.
- Kuwain and Sadeed weights: not publicly accessible (HTTP 401).

**Published model run directly (S2):** CATT (Apache-2.0, checkpoints in its GitHub release `v2`). Flag it as likely contaminated on the Fadel test, because it was trained on 1.33M Tashkeela lines.

**Which model gets served:** the most accurate model whose ONNX int8 p95 is ≤ 150 ms per line on 1 vCPU, with a DER change of ≤ 0.05 points vs PyTorch on 500 validation lines. Otherwise, serve the BiLSTM.

**Export (recommended): ONNX Runtime with dynamic int8** ([`quantize_dynamic`](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)).
- No calibration data, and it runs on any CPU.
- Keeps torch out of the image, so the image stays small, cold starts are faster, and the image fits Artifact Registry's 0.5 GB free tier.
- For the BiLSTM: export fp32, try int8, and keep int8 only if the parity test passes.

**Is a GPU needed? No.** A Cloud Run L4 costs [$0.0001867/s](https://cloud.google.com/run/pricing) (non-zonal) and [needs ≥ 4 vCPU, 16 GiB and instance-based billing](https://cloud.google.com/run/docs/configuring/services/gpu). That is about **$1.05/hour while an instance is up**, and GPUs are not in the free tier. Only R4 would need one: it is evaluated offline on Kaggle, and its serving cost is worked out on paper.

## 6. Evaluation protocol

### 6.1 Normalization
The same steps apply to references and outputs, replicating Fadel's [`diacritization_stat.py`](https://github.com/AliOsm/arabic-text-diacritization/blob/master/helpers/diacritization_stat.py):
- Remove tatweel (U+0640) from outputs and collapse whitespace. No Unicode NFC: it reorders stacked marks, which changes which mark counts as "first" (decided in step 1).
- Every character that is not an Arabic letter, a diacritic or a space becomes a space; whitespace is collapsed.
- Drop diacritics that do not follow a letter.

### 6.2 Classes (15)
- None.
- Fatha, damma, kasra, fathatan, dammatan, kasratan (U+064B–U+0650).
- Sukun (U+0652).
- Shadda (U+0651).
- Shadda combined with each of the six vowels and tanween.

Other marks (for example the dagger alif U+0670) follow Fadel's constants pickles, which I check in M1.

### 6.3 Metrics
- **Counted positions:** Arabic letters only. Spaces, digits, punctuation and Latin letters do not count.
- **DER** = wrong positions / counted positions.
- **WER** = words with at least one wrong position / words with at least one letter.
- **Case ending (CE)** = the diacritic on the last Arabic letter of each word. "Without CE" drops those positions.
- **Headline columns:** DER-CE, WER-CE, DER-noCE, WER-noCE, all including "no diacritic" positions (Fadel's primary columns). The variant excluding them is stored in the JSON.
- **Proof of compatibility (test):** the strict scorer reproduces Fadel's published Shakkala row (3.73 / 11.19 / 2.88 / 6.53) exactly. A line-for-line port of Fadel's script reproduces the Farasa and MADAMIRA tables and Mishkal's WER exactly; Mishkal's DER is not exactly reproducible (its output drops letters in 14 lines), and the strict scorer is within 0.03 of it.
- **WikiNews comparisons:** when a row is set against QCRI's table, also run QCRI's `EvalDiac.java` and show its number in its own column.

### 6.4 Text preservation
- **Preservation rate:** the % of output lines whose letters, after removing diacritics and normalizing, exactly equal the input's. Also report the share of gold words whose letters were altered or dropped (replaces the character edit rate: same signal, already computed by the alignment).
- **Strict scoring of non-preserved lines:**
  - Words are aligned on their undiacritized forms (difflib, as QCRI does).
  - Aligned words with identical letters are scored normally.
  - Changed or missing words count every position as wrong.
  - Inserted words are ignored.
- A "preserved lines only" DER is reported as a diagnostic.
- The R0–R3 classifiers preserve the text by construction; a property test (hypothesis) checks this.

### 6.5 Significance
- Paired bootstrap over lines ([Koehn 2004](https://aclanthology.org/W04-3250/)): B = 10,000, fixed seed.
- Compared: ΔDER and ΔWER (with CE) for the served model vs the best Gemini config, and R2 vs R3.
- Report the 95% CI and p.

### 6.6 Error buckets
All buckets come from the same per-position records:
- Case endings.
- Shadda positions.
- Proper nouns (WikiNews, from the `NOUN_PROP` tags in Farasa's `WikiNews.pos.ref`).
- Foreign or transliterated words (WikiNews POS tags, plus out-of-vocabulary words).
- Out-of-vocabulary vs in-vocabulary words.
- Line length: ≤ 20, 21–50, 51–100, > 100 words.
- CA vs MSA.
- A 15×15 confusion matrix.

### 6.7 Gemini protocol
- One fixed prompt: "add every diacritic, never change a letter, return JSON `{"lines": [...]}`".
- If the line count is wrong, retry once with a batch half the size; otherwise the line scores as a failure.
- Every raw response is cached on disk, keyed by a hash of (model, prompt, input), so reruns cost nothing.
- Record `usageMetadata` (prompt, output and thought tokens), latency, model ID and run date.

### 6.8 Latency protocol
- **Client:** one GitHub Actions job (`workflow_dispatch`) measures both Cloud Run and Gemini, so the network path is comparable. Server-side compute time comes from the logs.
- **Warm:** 20 warm-up requests, then 1,000 single-line requests at concurrency 1. Report p50/p95, and throughput with batch = 16.
- **Cold:** after ≥ 20 min idle (or after deploying a new revision), measure the first request. Repeat 10 times over several days and report the median and max, plus container start time.
- **Gemini:** 200 single-line requests per model, which stays within the free quota.

## 7. Cost model

**Unit:** 1k lines (Fadel lines average 43 words, WikiNews about 46), also given per 1M input characters.

### 7.1 Formulas
- **API cost per 1k lines** = 1,000 × (t_in·p_in + (t_out + t_think)·p_out) / 1e6, using measured tokens per line. The prompt and few-shot overhead is spread across the 20 lines of each request.
- **Cloud Run cost per 1k lines** (request-based billing, us-central1) = 1,000 · s · (vCPU · $0.000024 + GiB · $0.0000025) + (1,000 / b) · $0.40/1e6.
  - s = measured billable instance-seconds per line.
  - b = lines per request.
  - [Prices](https://cloud.google.com/run/pricing).

### 7.2 List prices on 3 Dec 2026 ([source](https://ai.google.dev/gemini-api/docs/pricing))
| Model | Input / output per 1M tokens | Note |
|---|---|---|
| 3.8 Flash | $0.75 / $3.75 | Rises to **$1.50 / $7.50 on 1 Jan 2027**; thinking tokens are billed as output |
| 3.5 Flash-Lite | $0.30 / $2.50 | — |

The Batch API is 50% off but is not available on the free tier. Prices live in `configs/prices.yaml`, with the source URL and date, and each result records the prices it used.

### 7.3 Illustrative numbers (replaced by measurements in M4)
- **BiLSTM:** at 10 ms per line on 1 vCPU / 1 GiB with b = 16, about **$0.0003 per 1k lines**.
- **Flash-Lite:** at about 160 input and 240 output tokens per line, about **$0.65 per 1k lines**, roughly 2,000× more.

### 7.4 Break-even
1. **Scale to zero** (what we deploy): no fixed cost, so the self-hosted model is cheaper at every volume. The real limit is the free tier, 180,000 vCPU-s a month, which is about 18M lines a month at 10 ms per line.
2. **Always warm** (min-instances = 1, removes cold starts; *not deployed, because it costs money*):
   - Fixed cost F = 2,592,000 s × ($0.0000025 idle per vCPU-s + $0.0000025 idle per GiB-s) = **$12.96 a month**.
   - Break-even N\* = F / (c_api − c_run). With the illustrative numbers, N\* ≈ **19K lines a month (about 640 a day)**.
3. **Capacity:** max-instances = 1 caps throughput at about 1/s lines per second, where s is the seconds of compute per line. At 10 ms per line that is about 100 lines per second. This is documented.

## 8. Experiment matrix

| ID | Run | Compute | GPU-h (rough) | API tokens, list-price equivalent | Actual spend |
|---|---|---|---|---|---|
| E0 | R0, R1 on both test sets | Laptop CPU | 0 | — | $0 |
| E1 | R2 BiLSTM × 3 seeds | Kaggle T4 | ~5 | — | $0 |
| E2 | R3 CAMeLBERT-char: 3 learning rates × 1 seed, then 3 seeds | Kaggle T4 (fp16) | ~6 | — | $0 |
| E3 | 3.8 Flash × {0, 5-shot} × {CA test, WikiNews} | Free tier, about 290 requests (20 lines each) | 0 | about $8 | $0 |
| E4 | 3.5 Flash-Lite, same grid | Free tier, about 290 requests | 0 | about $4 | $0 |
| E5 | Cloud Run latency and cold start | Cloud Run free tier, < 2,000 vCPU-s | 0 | — | $0 |
| E6 | Gemini latency, 200 requests per model | Free tier | 0 | < $1 | $0 |
| S1 | Qwen3-1.7B QLoRA, plus generation on both test sets | Kaggle T4 | ~8 | — | $0 |
| S2 | CATT inference | Laptop CPU or Kaggle | <1 | — | $0 |

- **GPU total:** about 11 h for the MVP and about 20 h with stretch, spread over weeks.
  - [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage): "30 hours or sometimes higher" per week, [12-hour sessions, T4 ×2 or P100](https://www.kaggle.com/docs/notebooks). Checkpoint to `/kaggle/working` every 30 min.
  - Backup: Google Colab's free tier, as long as it involves no paid compute units.
- **Free Gemini limits** (requests per day) are shown only [in AI Studio](https://ai.google.dev/gemini-api/docs/rate-limits). Runs resume from the cache, so a low daily cap only stretches a run over several days.

## 9. Repo layout, tooling, CI and serving

### 9.1 Layout
```
pyproject.toml  uv.lock  .python-version  .env.example  .pre-commit-config.yaml  Makefile
configs/        data.yaml  bilstm.yaml  bert_char.yaml  qwen_lora.yaml  gemini.yaml  prices.yaml
src/tashkeel/
  data/         download.py (pinned commit + SHA-256)  normalize.py  loaders.py  dedupe.py
  metrics/      der_wer.py (Fadel-compatible)  preservation.py  align.py  bootstrap.py  buckets.py
  models/       baselines.py  bilstm.py  bert_char.py  lora_decoder.py
  llm/          gemini.py  prompts.py  cache.py
  export/       onnx_export.py  quantize.py  parity.py
  bench/        latency.py  cost.py
  reports/      tables.py
  cli.py        # `uv run tashkeel <train|eval|llm|export|bench|tables>`
service/        app/{main,inference,settings,logging,metrics}.py  Dockerfile
kaggle/<run>/   kernel-metadata.json + thin notebook: pip install repo@SHA, run the CLI
infra/          gcp_setup.sh  wif.sh  budget_killswitch/ (run by hand, only after your OK)
demo/           app.py (Gradio)  requirements.txt
tests/          test_metrics.py (golden examples + Shakkala reproduction)  test_normalize.py  test_service.py
results/        <test_set>/<system>.json  latency/*.json  cost.json  (committed, versioned)
docs/           writeup.md  model_card.md  cost_model.md
```

### 9.2 Tooling
- **Package manager:** [uv](https://docs.astral.sh/uv/), recommended. It has a lockfile; use `uv sync --frozen`, and `uv export` produces the requirements for Kaggle and Docker. Python 3.12.
- **Lint and tests:** ruff (lint and format), mypy on `src/`, pytest with hypothesis, pre-commit.
- **Config:** one YAML per experiment, validated with pydantic. The service is configured by env vars through pydantic-settings.
- **Reproducibility:**
  - Seeds for Python, NumPy and torch. Report mean ± sd over 3 seeds, because cuDNN LSTMs are not fully deterministic.
  - Each result JSON records the git SHA, config hash, data SHA-256, seed, model ID and revision, hardware, prices and date.
- **One command per experiment:** `uv run tashkeel train configs/bilstm.yaml`. On Kaggle, run `kaggle kernels push -p kaggle/bilstm`; the notebook calls the same CLI.
- **Tables:** `uv run tashkeel tables` rewrites the README between `<!-- results:start/end -->` markers. CI fails if the tables are stale (`--check`).

### 9.3 Service
| Item | Details |
|---|---|
| Endpoints | `POST /diacritize` `{"text"}`; `POST /diacritize/batch` `{"texts": [...]}` (≤ 16 texts, ≤ 2,000 chars each); `GET /health`; `GET /metrics` (prometheus-client: requests, latency histogram, chars histogram) |
| Request IDs | `X-Request-ID` is read or generated (uuid4) and echoed. `X-Cloud-Trace-Context` is mapped to `logging.googleapis.com/trace` |
| Env vars | `MODEL_PATH`, `MODEL_ID`, `MAX_CHARS`, `MAX_BATCH`, `ORT_THREADS`, `LOG_LEVEL`, `LOG_INPUT_TEXT=false`, `PORT` |
| Logs | One JSON line per request: `severity`, `request_id`, `route`, `status`, `latency_ms`, `n_texts`, `chars_in`, `chars_out`, `model_id`. **No text unless `LOG_INPUT_TEXT=true`** |
| Image | `python:3.12-slim`, multi-stage build: fastapi, uvicorn, onnxruntime, numpy, prometheus-client. Model baked in, non-root user. Target < 250 MB |
| Platform-neutral | Nothing in the code is specific to Cloud Run. The same image runs on Kubernetes (liveness on `/health`, scraping `/metrics`) |

### 9.4 Cloud Run, CI/CD and $0 guardrails
Everything here is set up **before the first deploy, after your OK.**

**Two projects:**
- `tashkeel-serve`: billing linked, for Cloud Run and Artifact Registry.
- The Gemini key lives in a project with **no billing**. [Linking billing moves it to paid Tier 1](https://ai.google.dev/gemini-api/docs/rate-limits).
- The key is only ever in your local `.env`. It never goes to Cloud Run.

**Cloud Run settings:** `us-central1` (Tier 1 prices, plus [1 GiB a month of free outbound data from North America](https://cloud.google.com/run/pricing)); request-based billing; 1 vCPU, 1 GiB (512 MiB if it fits); concurrency 4; min 0, max 1; 30 s timeout; startup CPU boost.

**Budget and kill switch:**
- Budget scoped to the project, $1, with alerts at 50%, 90% and 100%.
- Alerts go to Pub/Sub, which triggers Google's [disable-billing function](https://cloud.google.com/billing/docs/how-to/disable-billing-with-notifications). Its warning: resources "might be irretrievably deleted"; everything is redeployable from git.
- The budget must count free-tier discounts so that free usage shows as $0. I verify this in the console.

**Do not enable:**
- The Container Scanning API: [$0.26 per scan, and billing starts as soon as it is enabled](https://cloud.google.com/artifact-analysis/pricing). Trivy in CI scans instead.
- Managed Prometheus.
- Cloud Build.

**Artifact Registry:** a cleanup policy keeps only the newest image, to stay under the [0.5 GB free tier](https://cloud.google.com/free/docs/free-cloud-features).

**CI and deploy workflows:**
- `ci.yml` (PR and push): `uv sync --frozen`, then ruff, mypy, pytest, `tables --check`, docker build, and a Trivy scan (fails on fixable HIGH or CRITICAL).
- **Every action is pinned to a full commit SHA.** Trivy must be ≥ v0.35.0, because [76 of 77 trivy-action tags were hijacked in March 2026](https://github.com/aquasecurity/trivy/security/advisories/GHSA-69fq-xp46-6x23).
- `deploy.yml` (main only):
  1. Authenticate with [google-github-actions/auth](https://github.com/google-github-actions/auth) through **Workload Identity Federation**. The attribute condition restricts it to `amrkhaled229/tashkeel` on `refs/heads/main`.
  2. Push `…/tashkeel/api:<sha>`.
  3. `gcloud run deploy` with the flags above.
  4. Smoke-test `/health` and one `/diacritize`.
- The deployer service account gets only `artifactregistry.writer` on the repository, `run.developer` on the service, and `iam.serviceAccountUser` on the runtime service account. The runtime account has no roles.
- GitHub Actions minutes are [free for public repos](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions).

**Demo:**
- An HF Space on [free CPU Basic hardware](https://huggingface.co/pricing) (2 vCPU, 16 GB; it sleeps when idle).
- Live input goes to **our model through Cloud Run only**.
- The Gemini column comes from **cached** benchmark outputs for 30 curated lines, each shown with the reference and character-level differences highlighted. Visitors' text is never sent to Gemini's free tier, [which Google may use to improve its products](https://ai.google.dev/gemini-api/terms).

## 10. Milestones

Some weeks are kept light, and Mon 11 – Tue 26 Jan is a break with no project work.

| Window | Hours | Deliverable | Done when |
|---|---|---|---|
| Thu 3 – Sun 13 Dec | 5 | **M0:** uv skeleton, pre-commit, CI (lint and tests), `.env.example`, data download scripts with checksums, loaders, normalization | CI is green. The loaders return 50,000 / 2,500 / 2,500 lines and the WikiNews lines. Dedupe report written |
| Mon 14 – Sun 20 Dec | 2 | Read Fadel's metric code and constants, and write the golden test cases | — |
| Mon 21 Dec – Sun 3 Jan | 6 | **M1:** Fadel-compatible DER/WER, preservation, alignment; R0 and R1; results JSON feeding the README table | The Shakkala row reproduces exactly. R0 and R1 appear in the README |
| Mon 4 – Sun 10 Jan | 4 | **M2a:** BiLSTM code, first Kaggle run | Validation DER logged. **First checkpoint** |
| Mon 11 – Tue 26 Jan | 0 | Break | — |
| Wed 27 Jan – Sun 7 Feb | ~35 | **M2b/M3:** BiLSTM × 3 seeds; Gemini harness, with runs started on day 1 (they continue in the background); R3 CAMeLBERT-char; FastAPI, ONNX int8 and parity, Docker image (local) | Every MVP row is in `results/`. The parity test passes |
| Mon 8 – Sun 14 Feb | ~20 | **M4:** GCP guardrails (with your OK), WIF, CI/CD deploy, latency and cold-start runs, cost model, bootstrap and error buckets | Live URL. CI badge green. `latency/*.json` and `cost.json` written |
| Mon 15 – Sun 21 Feb | ~15 | **M5:** HF model card, demo Space, README trade-off table, write-up, headline result | **Public MVP, Sun 21 Feb 2027** |
| 22 Feb – 7 Mar | ~30 | S1: LoRA decoder | Its row is in the results |
| 8 – 21 Mar | ~30 | S2: extra test sets and CATT. S3: Egyptian set (about 10 h of annotation) | Rows plus a dialect section in the README |

## 11. Public "done" checklist
- [ ] GitHub README:
  - pitch;
  - the trade-off table (accuracy, preservation, p50/p95 warm and cold, cost per 1k lines, break-even);
  - published scores next to ours;
  - the CA vs MSA split;
  - how to reproduce, with one command per row.
- [ ] CI badge green. Images scanned. No secrets in git history (a gitleaks run in CI).
- [ ] HF model card(s): data, metrics on both test sets, limits (CA-heavy, MSA gap, no dialects), licence, ONNX file.
- [ ] Live Cloud Run endpoint, with a curl example in the README. Budget and kill switch shown in `docs/cost_model.md`.
- [ ] HF Space demo linked from the README.
- [ ] `docs/writeup.md` (about 1,200 words, also posted publicly): the question, the setup, the results, the honest trade-off, what was surprising.
- [ ] `results/` regenerates every table. Every number carries its source and date.

## 12. Headline result (fill in after M5)
One sentence for the top of the README and the write-up.
- **If the small model wins:** "A [N]M-parameter diacritizer reaches DER [x]% / WER [y]% on the Tashkeela benchmark ([x2]% DER on WikiNews MSA), beating Gemini 3.8 Flash few-shot by [z] points at [u]% of its cost per 1k sentences, with p95 [v] ms on 1 vCPU and 100% text preservation (Gemini: [w]%). It runs on Cloud Run with WIF-based CI/CD, image scanning and structured logging at $0/month."
- **If Gemini wins on MSA:** "…within [z] DER points of Gemini 3.8 Flash on MSA and [z2] points better on Classical Arabic, at [u]% of the cost and [k]× lower p95 latency (… ms vs … ms)…"

## 13. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Tashkeela's GPLv2 terms and the weights licence | Never re-host data; ship download scripts. The weights licence is your call (open question). The model card names the data and its licence |
| Gemini beats our models on MSA | Expected from §2.3. Report it. The headline becomes CA accuracy plus cost, latency and preservation; the headline in §12 has both versions |
| The LoRA decoder doesn't beat the BiLSTM | Likely: Sadeed used 8×A100 and 1M examples. Report it as a finding. It is a stretch rung, so the MVP doesn't depend on it |
| LLMs alter the text and break the metric | Strict alignment scoring plus the preservation rate (§6.4). One retry for malformed JSON. All raw outputs kept |
| Free Gemini quota too low, or models deprecated | Pack 20 lines per request, cache responses, resume across days, fall back to the 500-line subset. Record the model ID, date and prices |
| Free-tier data use | Only public benchmark text is sent. The demo never forwards visitor text to Gemini |
| A surprise bill | Two projects; max-instances = 1; $1 budget; kill switch; scanning API off; Artifact Registry cleanup; scale to zero (no min instances) |
| Slow cold start on CPU | No torch in the image, model baked in, startup CPU boost, small image. Measured and documented. Min-instances are not an option (they cost money) |
| Kaggle quota or session limits | Checkpoint every 30 min and resume. Colab's free tier as backup |
| Test contamination | CATT was trained on Tashkeela; Gemini may have seen WikiNews (the CATT paper suspects this for GPT-4). Flag both. WikiNews-2024 and the dialect set are fresher |
| Metric mismatch with papers | Reproduce Fadel's Shakkala row in a test. Use QCRI's scorer whenever comparing with their table |
| Schedule slips | First checkpoint on 10 Jan. Cut order in §1 |

## 14. Open questions for you
1. **Free tier sharing.** Always Free is counted [per billing account, across projects](https://cloud.google.com/run/pricing). If other projects on the same billing account use Cloud Run or Artifact Registry, they share the allowance; a separate billing account gives tashkeel its own.
2. **Gemini free limits.** In a project with no billing, what RPM and RPD does AI Studio show for `gemini-3.8-flash` and `gemini-3.5-flash-lite`? This decides between the full CA test and the 500-line subset.
3. **Weights licence.** MIT (my recommendation; Fadel's models are MIT and CATT is Apache-2.0), or GPLv2 to mirror Tashkeela?
4. **Names.** Is the GitHub repo `amrkhaled229/tashkeel`, public from day one? Which Hugging Face username should host the model and the Space?
5. **Second API.** Skip it (my recommendation: GitHub Models [retired in July 2026](https://docs.github.com/en/github-models/use-github-models/prototyping-with-ai-models) and OpenAI has no free tier), or use Mistral's [free Experiment plan](https://help.mistral.ai/en/articles/450104-how-can-i-try-the-api-for-free-with-the-experiment-plan)? Requests on that plan may be used to train Mistral's models, and its limits are only shown in its console.
6. **Kaggle.** Does your quota page show 30 h or more, and can you enable a GPU and internet in a notebook? Kaggle gives [+15 h a week to linked Colab Pro accounts](https://www.kaggle.com/docs/notebooks).

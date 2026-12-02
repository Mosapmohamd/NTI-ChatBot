# NTI chunking experiment

## Design

The baseline executes the committed 300-word, 40-word-overlap splitter at
`cf4e458` against the current source. The previous CSV and chunks are available
in Git at that commit. E02 through E22 compare fixed windows, recursive
paragraph/list/sentence boundaries, heading-aware windows, record-aware
hybrid variants, and sentence-group embedding splits. The matrix lives in
`chunking_benchmark.py`. E13 versus E18 removes the deterministic metadata
prefix. E13 versus E15 through E17 changes overlap alone. Section boundaries
can reduce realized overlap.

The [Advanced RAG indexing notebook](https://github.com/NisaarAgharia/Advanced_RAG/blob/main/04_Indexing_To_VectorDBs.ipynb)
informed the character and token window comparison, structural segmentation,
and parent-document preparation. Small chunks carry source record IDs and
neighbor IDs for future expansion. The experiment builds no production
retriever and adds no generated propositions or summaries.

The benchmark uses [quantized multilingual E5-small](https://huggingface.co/Xenova/multilingual-e5-small)
because the repository identifies BGE-M3's output dimension and had no local
BGE-M3 model assets. As a result, the experiment estimates comparative
performance for E5-small. Its 512-token input limit includes the passage
prefix, contextual metadata, and special tokens. Token counts come from the
bundled SentencePiece tokenizer. Dense retrieval uses CPU ONNX, attention-mask
mean pooling, L2 normalization, and exact dot products. Query and passage
prefixes are fixed. Embeddings remain in process memory and are reused by
exact text, role, and model file hash. No embedding vectors are written.

For semantic splitting, sentence and paragraph ends form adjacent groups of
roughly 40 to 128 tokens. Long individual groups are windowed. E19 and E20
cut at the 90th and 75th percentile of adjacent cosine distance within each
structural section. A cut requires at least 64 preceding and 40 trailing
tokens. E21 uses the 90th percentile on oversized heading sections of the
hybrid splitter. All variants use the same tokenizer and final input budget.
Small related heading sections can share a chunk. Table text stays in source
order, and split table continuations carry the original header in the
embedding representation. Exact text and half-open source offsets are kept
separately.

The five aggregated FAQ parents are stored with a parent-only indexing policy.
Each of the 93 scoped FAQ pairs is indivisible. Configurations whose FAQ would
overflow retain its text and mark it ineligible for embedding. Shared module
content is stored once and track metadata retains references. All candidate
records retain source, recommendation, and application URL distinctions.
The benchmark preserves navigation and source boilerplate rather than
applying a lossy cleanup ablation.

## Ground truth and measurements

The frozen annotations were authored and checked against the original records
before comparing configurations. They include the five FAQ scopes, technical
details, program comparisons, an Arabic PDF, registration and navigation.
Each requirement is an exact source slice or a structured path and value.
Offsets count Unicode code points and use a half-open interval. Equivalent
intents share the same deterministic development/held-out assignment.
Answerable queries alone contribute to definitive metrics. Snapshot-only,
ambiguous, absent, and live-verification questions have diagnostic rankings.
The corpus is a single-author benchmark with heavy FAQ representation. It
has no independent human adjudication or exhaustive relevance labels for
open-ended recommendations. Untested recommendations may still be relevant.

Structural coverage is the union of exact source spans across non-whitespace
characters. Parent and indexable core coverage are reported separately.
Heading and table integrity count complete heading lines and complete table
rows appearing in at least one chunk. The duplicate metric compares collapsed
whitespace within the same record. Cross-initiative FAQ duplicates are
legitimate. Realized overlap counts tokens and characters in intersecting
consecutive source spans. Tiny means fewer than 32 text tokens. The reported
length distribution covers indexable chunk text, and embedding totals count
the full actual model input. Metadata mismatches compare retained fields
against the original record. Oracle grouping in the summary is by language,
category, difficulty, and split.

The oracle matches source identity and offsets, or an exposed metadata path
and its value. It measures text-only evidence, evidence with metadata,
parent-only stored evidence, and parent/shared expansion separately.
Completeness means every required unit is covered. Direct single-chunk
answerability uses only single-record queries as its denominator. Minimum
chunks uses exact set cover over evidence masks. Incomplete queries have a
null minimum. These figures measure evidence preservation.

BM25 uses Unicode words, case folding, Arabic diacritic and tatweel removal,
and initial-alef/final-ya normalization with k1=1.2 and b=0.75. Dense and BM25
use the same indexable passages, original query strings, and chunk-ID
tie-break. Build times include index construction and, for dense, any newly
encoded documents and query texts. Per-query timings cover scoring and
ranking over the built index, excluding model encoding. Dense build times
are cache-aware and depend on experiment order.

Record-level metrics deduplicate by first source-record occurrence. Hit is
any relevant record, recall divides retrieved relevant records by annotated
relevant records, precision divides by k, and MRR is inverse first relevant
rank through 10. nDCG uses binary relevance and an ideal list of the annotated
relevant records. Chunk evidence recall is the union of exact annotated
units in the first k chunks divided by required units. Chunk precision is
the fraction of the first k chunks containing any qualifying evidence unit.
The fixed-budget comparison takes a contiguous ranked prefix of up to 10
chunks and stops before 1,536 total model input tokens. No parent/shared
expansion is used in the measured retrieval result.

## Reproduce

Use Python 3.14 for the pinned experiment environment. Download the public
`tokenizer.json` and `onnx/model_quantized.onnx` assets from
`Xenova/multilingual-e5-small` into the same local directory. The model SHA-256
used in this run is recorded in `chunking_evaluation_summary.json`. Run from
the repository root:

```powershell
python -m pip install -r evals/chunking-requirements.txt
python -m evals.chunking_annotations
python -m evals.chunking_benchmark --model-dir .venv/nti-e5-small --output .venv/nti-reproduction --chunks .venv/nti-reproduction/chunks.jsonl
python -m pytest tests/data -q
```

The benchmark reads frozen annotations and verifies the source checksum.
`chunking_experiments.csv` contains aggregate configuration results.
`chunking_evaluation_summary.json` contains cohort breakdowns and model
settings. `chunking_question_results.jsonl` records exact oracle mappings.
`retrieval_eval_results.jsonl` records actual ranked chunks and evidence
masks. `chunking_source_manifest.json` accounts for the records in the chosen
export. `data/chunked/chunks.jsonl` is that export. Filter on `indexable` and
embed only `embedding_text`, adding the E5 passage prefix when using this
model. The chunk offsets extract the unmodified `text` from the source record.

## Measured results

Selected **E20** (semantic, 512 tokens, 0 requested overlap). The development selection used DENSE evidence recall under a fixed 1,536-token retrieved-context budget, with evidence recall@5, MRR@10 and input-token cost as tie-breaks.

Across 124 frozen queries, 112 were answerable and scored. The selected configuration retained 115 evidence units with metadata, corresponding to 100.0% micro and 100.0% macro coverage. Text-only coverage was 87.8%. Direct single-chunk coverage was 100.0% across 109 single-record queries.

The export contains **1128 chunks**, including 1123 indexable and 5 stored FAQ parents. All 372 source records, 93 atomic FAQ answers, 140 popup targets, and 413 memberships were accounted for. The largest indexed input is 512 tokens. Total indexed input is 218,427 tokens. There are no duplicate chunk IDs, source metadata mismatches, or split table rows in the selected export.

The experiment wall time was 4608.9 seconds. Dense and BM25 timings for each configuration are included in the CSV. Source SHA-256 matched the original at the end of the run.

| Experiment | Status | Chunks | Oracle complete | BM25 held-out evidence R@5 | Dense held-out evidence R@5 | Dense dev 1,536-token evidence recall |
|---|---|---:|---:|---:|---:|---:|
| E01 | completed | 612 | 98.2% | 9.1% | — | — |
| E02 | completed | 1123 | 100.0% | 14.5% | 28.2% | 46.5% |
| E03 | completed | 622 | 100.0% | 18.2% | 30.9% | 44.7% |
| E04 | completed | 1208 | 100.0% | 16.4% | 27.3% | 46.5% |
| E05 | completed | 810 | 100.0% | 16.4% | 27.3% | 41.2% |
| E06 | completed | 639 | 100.0% | 18.2% | 29.1% | 43.9% |
| E07 | invalid | — | — | — | — | — |
| E08 | completed | 901 | 100.0% | 19.1% | 28.2% | 46.5% |
| E09 | completed | 748 | 100.0% | 19.1% | 30.0% | 41.2% |
| E10 | invalid | — | — | — | — | — |
| E11 | completed | 1277 | 100.0% | 20.9% | 27.3% | 46.5% |
| E12 | completed | 901 | 100.0% | 19.1% | 28.2% | 46.5% |
| E13 | completed | 748 | 100.0% | 19.1% | 30.0% | 41.2% |
| E14 | invalid | — | — | — | — | — |
| E15 | completed | 740 | 100.0% | 19.1% | 30.0% | 41.2% |
| E16 | completed | 744 | 100.0% | 19.1% | 30.0% | 41.2% |
| E17 | completed | 760 | 100.0% | 19.1% | 30.0% | 39.5% |
| E18 | completed | 738 | 100.0% | 15.5% | 12.7% | 34.2% |
| E19 | completed | 954 | 100.0% | 19.1% | 29.1% | 46.5% |
| E20 | completed | 1128 | 100.0% | 17.3% | 30.9% | 48.2% |
| E21 | completed | 782 | 100.0% | 19.1% | 30.0% | 43.0% |
| E22 | invalid | — | — | — | — | — |

### Selected configuration, held-out by language

| Language | Answerable queries | BM25 evidence R@5 | Dense evidence R@5 | BM25 MRR@10 | Dense MRR@10 |
|---|---:|---:|---:|---:|---:|
| ar | 1 | 100.0% | 100.0% | 100.0% | 100.0% |
| ar-EG | 41 | 0.0% | 17.1% | 0.3% | 11.4% |
| en | 7 | 85.7% | 71.4% | 45.0% | 38.2% |
| mixed | 6 | 41.7% | 66.7% | 57.9% | 61.1% |

The legacy baseline produced 612 chunks, carried 2789 metadata field mismatches and had a maximum model input of 1235 tokens. Its dense result was excluded to avoid truncation.

E07, E10, E14 and E22 exceed the tested model's input limit. Where E08/E12 or E09/E13 produce the same observations, the heading window and the record-aware hybrid share the same section packing and atomic FAQ/table safeguards. Their results are equivalent configurations, so differences from them should not be interpreted as independent effects.

The benchmark is dominated by explicitly scoped FAQ questions. The strict labels can miss legitimate alternative sources. A cohort with only a few answerable queries is descriptive, and these measurements should be repeated with the downstream model before deployment.

### Representative outputs

- `faq_pair-1a190ba1e7cc7f8900ad-309463ee9935f30a` keeps the faq pair source span `[0, 165]` and points to https://www.nti.sci.eg/dey/HireReady.html.
- `shared_module-9c192fd926785fbb4ec2-4ddf7a00e9b6bd1b` keeps the shared module source span `[0, 1139]` and points to https://www.nti.sci.eg/dey/pages/modules/careerDev4m.html.
- `initiative_section-99acacce44467bcdcb52-0ffea31dd3ff8866` keeps the initiative section source span `[353, 693]` and points to https://www.nti.sci.eg/ProGIG/labtop.pdf.

## Runtime and checkpoint

The mean of logged processing, indexing, and query-scoring stages was 216.4 seconds over 18 completed configurations. Total elapsed run time divided by those configurations was 256.1 seconds, including validation, bookkeeping, and checkpoint overhead.

| Semantic experiment | Measured splitter seconds | Dense build seconds | Recorded breakpoints |
|---|---:|---:|---:|
| E19 | 202.0 | 129.0 | 254 |
| E20 | 17.5 | 92.7 | 465 |
| E21 | 16.7 | 16.1 | 77 |

The original run continued in the same Python process while the checkpoint was attached. After attachment, telemetry measured 6,483 reused passage inputs, 4,879 reused sentence-group inputs, and 1,364 reused query inputs. The process did not count its early embedding batches. A single CPU ONNX session used length-sorted batches of up to 24. Semantic groups were encoded per section, often in small batches. The installed runtime did not expose a local GPU execution provider.

The checkpoint retains its separately labeled provisional export. The final file was produced after matrix selection and its E20 breakpoint offsets match the recorded checkpoint locations exactly.

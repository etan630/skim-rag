# SKIM-RAG

SKIM-RAG evaluates context compression for retrieval-augmented question answering. It compares uncompressed context, sentence filtering, LLMLingua-2 token compression, and hybrid variants on TriviaQA and HotpotQA using FLAN-T5. Experiments measure exact match, F1, token compression ratio, and latency. Context comes from each dataset; a separate retriever or API server is not required.

## Setup

- Python 3.12 recommended (Python 3.10+ required).
- Internet access for the initial dependency, dataset, and model downloads.
- A CUDA-capable GPU is recommended for full experiments. CPU execution is supported but slower.

```bash
git clone https://github.com/etan630/skim-rag.git
cd skim-rag

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

No API keys or `.env` file are required. The datasets and models are publicly available on Hugging Face and downloaded automatically as needed. Evaluation streams dataset rows rather than downloading the entire dataset. Allow several GB of disk space for model weights and caches.

To use a project-local Hugging Face cache for all scripts, optionally run:

```bash
export HF_HOME="$PWD/hf_cache"
```

Run the following commands from the repository root with the virtual environment active.

## Run experiments

Start with a single HotpotQA evaluation using the uncompressed baseline:

```bash
python scripts/run_eval.py \
  --dataset-config configs/data/hotpotqa.yaml \
  --method-config configs/methods/no_compression.yaml \
  --model-config configs/model/qa_model.yaml \
  --limit 2 \
  --output runs/smoke.jsonl
```

Use `configs/data/triviaqa.yaml` to evaluate TriviaQA or select another method YAML in `configs/methods/`:

| Method | Compression |
| --- | --- |
| `no_compression` | None |
| `sentence_only` | Retain sentences by question relevance |
| `token_only` | LLMLingua-2 token compression |
| `hybrid` | Sentence filtering followed by token compression |
| `hybrid_reorder` | Hybrid with sentences ordered by relevance |
| `hybrid_queryaware` | Hybrid with reordering and matching question terms preserved during token compression |

The dataset configs default to 50 validation examples; pass `--limit` to override this. Model settings are in `configs/model/qa_model.yaml`, and compression ratios are in the method configs.

Run the full pilot (both datasets, all six methods) or a smaller ablation study:

```bash
python scripts/run_pilot.py --output-dir runs/pilot
python scripts/run_ablation.py --dataset hotpotqa --study components --quick --output-dir runs/ablation
```

The ablation script supports `--study sentence_ratio`, `token_ratio`, `components`, or `all` (default), and `--dataset triviaqa`, `hotpotqa`, or `both`. The default limit is 200 examples per dataset; `--quick` uses 20. Run `python scripts/run_ablation.py --help` for all options.

Pilot and ablation scripts skip existing output files to resume completed runs. Use a new output directory when changing settings or rerunning experiments. The commands above keep new outputs separate from the historical results committed under `results/`.

## Generate results

Create summary CSVs and plots using your local runs:

```bash
python scripts/make_tables.py --source both --results-dir runs
```

Outputs are saved in `runs/final_tables/`. To analyze the checked-in results without downloading models or datasets:

```bash
python scripts/make_tables.py --source both --output-dir runs/reference-tables
```

Component comparisons and ratio sweeps are summarized separately, with example counts in the CSVs. The historical component runs contain 500 HotpotQA and 20 TriviaQA examples per method. The original experiment outputs and graphs remain in `results/` and `graphs/`; new runs may differ because prompt handling and query-aware compression have been corrected.

## Additional commands

```bash
# Run local unit tests (no models or datasets required)
python -m unittest discover -s tests -v

# Optional: export 50 preprocessed validation examples per dataset
python scripts/preprocess_data.py

# Optional: download the complete datasets (large downloads)
python scripts/download_data.py
```

For Georgia Tech PACE ICE users, `submit_jobs.sh` submits six GPU ablation jobs through SLURM. Activate a virtual environment installed on cluster-accessible storage, then preview with `bash submit_jobs.sh --dry-run` or submit with `bash submit_jobs.sh`. SLURM is not required for local execution.

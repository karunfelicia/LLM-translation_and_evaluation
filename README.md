# Thesis translation pipeline

FLORES+ English→{deu,tur,hye} translation and evaluation (Llama 3.1 8B, Qwen3 8B; NLLB excluded from merge/eval).

Scripts-only repository. Benchmark data and generated outputs stay on your machine and are not committed here.

## What's here

```
scripts/          # pipeline scripts
requirements.txt
```

After running step 1 locally, `data/raw/` and `data/merged/` are created on disk (gitignored).

## Data (FLORES+)

This project uses **[FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus)**, managed by the [Open Language Data Initiative (OLDI)](https://oldi.org), licensed under **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**.

To use the data:

1. Create a Hugging Face account and **accept the FLORES+ terms** on the [dataset page](https://huggingface.co/datasets/openlanguagedata/flores_plus) (including the agreement not to re-host the benchmark where web crawlers can scrape it).
2. Run `huggingface-cli login`.
3. Run step 1 below to download and save files locally.

**Do not commit or publicly re-host FLORES+ sentence text** (e.g. as plain CSV on GitHub). This repo contains only the code to fetch and process the data locally.

## Dependencies

```bash
pip install -r requirements.txt
```

Step 1 needs Hugging Face access (see above). Step 2 (translation) needs Ollama for Llama/Qwen.

## Run order

**Steps 1–3** — data paths under this directory (local, gitignored):

1. `python scripts/step1_load_and_save_raw_data.py` → `data/raw/`, `data/merged/flores_plus_aligned_full.csv`
2. `python scripts/translation_thesis.py` → `data/translation_outputs/*.out.csv`
3. `python scripts/step2_merge_outputs.py` → `data/merged/all_translations_long.csv`

**Steps 4–5** — eval outputs go outside this repo:

```bash
export THESIS_EVAL_OUTDIR=/path/to/your/eval_outputs/notebook_run
```

4. Run `scripts/LLM_evaluation_thesis.ipynb`
5. `python scripts/COMET_evaluation_thesis.py` (cluster GPU; merges COMET into the same dir)

"""
Step 1: Load & Save Raw Data
Load dev and devtest splits for all 4 languages from FLORES+ (Hugging Face).
Build aligned parallel dataframe and save per-language/domain CSVs locally.

Requires Hugging Face login and accepting FLORES+ terms:
https://huggingface.co/datasets/openlanguagedata/flores_plus

Do not commit or publicly re-host the downloaded sentence text (CC BY-SA 4.0;
OLDI request: avoid crawlable plain-text redistribution).
"""

from pathlib import Path

import pandas as pd
from datasets import load_dataset
import huggingface_hub

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PIPELINE_ROOT = _SCRIPTS_DIR.parent
RAW_DIR = _PIPELINE_ROOT / "data" / "raw"
MERGED_DIR = _PIPELINE_ROOT / "data" / "merged"

huggingface_hub.login()

languages = {
    "eng": "eng_Latn",
    "deu": "deu_Latn",
    "tur": "tur_Latn",
    "hye": "hye_Armn"
}

print("=" * 80)
print("STEP 1: LOAD & SAVE RAW DATA")
print("=" * 80)

print("\nLoading datasets...")
dfs = {}
for lang_short, lang_code in languages.items():
    print(f"  Loading {lang_short} ({lang_code})...")
    dev = load_dataset("openlanguagedata/flores_plus", lang_code, split="dev").to_pandas()
    devtest = load_dataset("openlanguagedata/flores_plus", lang_code, split="devtest").to_pandas()
    
    # Combine with split column preserved
    combined = pd.concat([dev, devtest], ignore_index=True)
    dfs[lang_short] = combined
    
    print(f"    ✓ dev: {len(dev)} sentences")
    print(f"    ✓ devtest: {len(devtest)} sentences")
    print(f"    ✓ total: {len(combined)} sentences")

print("\n" + "-" * 80)
print("Building aligned parallel dataframe...")

# Start with English as base
df = dfs["eng"][["id", "split", "domain", "topic", "url", "text"]].rename(
    columns={"text": "src_eng"}
)

# Merge other languages
for lang_short in ["deu", "tur", "hye"]:
    df_lang = dfs[lang_short][["id", "split", "text"]].rename(
        columns={"text": f"ref_{lang_short}"}
    )
    df = df.merge(df_lang, on=["id", "split"], how="inner")

print(f"\n✓ Aligned dataframe created: {len(df)} rows")
print(f"  Splits: {df['split'].value_counts().to_dict()}")
print(f"  Domains: {df['domain'].value_counts().to_dict()}")

# create output directories
RAW_DIR.mkdir(parents=True, exist_ok=True)
MERGED_DIR.mkdir(parents=True, exist_ok=True)

# save full aligned dataset
full_path = MERGED_DIR / "flores_plus_aligned_full.csv"
df.to_csv(full_path, index=False)
print(f"\n✓ Saved full aligned dataset: {full_path}")

# save per-language/domain files
print("\n" + "-" * 80)
print("Creating per-language/domain files...")

domains = sorted(df["domain"].unique())
target_langs = ["deu", "tur", "hye"]

file_count = 0
for lang in target_langs:
    ref_col = f"ref_{lang}"
    print(f"\n{lang}:")
    
    for domain in domains:
        subset = df[df["domain"] == domain].copy()
        subset = subset[["id", "split", "domain", "src_eng", ref_col, "url"]]
        subset = subset.rename(columns={ref_col: "reference"})
        
        filename = RAW_DIR / f"{lang}_{domain}.csv"
        subset.to_csv(filename, index=False)
        file_count += 1
        
        dev_count = len(subset[subset["split"] == "dev"])
        devtest_count = len(subset[subset["split"] == "devtest"])
        print(f"  ✓ {lang}_{domain}.csv ({dev_count} dev + {devtest_count} devtest = {len(subset)} total)")

print("\n" + "=" * 80)
print("STEP 1 COMPLETE!")
print("=" * 80)
print(f"\n✓ Created {file_count} per-language/domain files")
print(f"✓ All files saved in {RAW_DIR}")
print(f"\nNext step: run translation_thesis.py, then step2_merge_outputs.py")

"""Merge translation *.out.csv files into one long-format CSV for evaluation."""

import argparse
import os
import re
import sys
import glob
from pathlib import Path

import pandas as pd

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PIPELINE_ROOT = _SCRIPTS_DIR.parent
DEFAULT_ALIGNED = _PIPELINE_ROOT / "data" / "merged" / "flores_plus_aligned_full.csv"
DEFAULT_OUTPUTS_DIR = _PIPELINE_ROOT / "data" / "translation_outputs"
DEFAULT_OUT = _PIPELINE_ROOT / "data" / "merged" / "all_translations_long.csv"

# llama|qwen only; NLLB left out.
FILENAME_RE = re.compile(
    r"^(?P<model>llama|qwen)_"
    r"(?P<lang>deu|tur|hye)_"
    r"(?P<domain>wikibooks|wikinews|wikivoyage)_"
    r"(?P<prompt>.+?)\.out\.csv$"
)

TARGET_LANGS = ["deu", "tur", "hye"]
REF_COL = {lang: f"ref_{lang}" for lang in TARGET_LANGS}


def load_aligned(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: aligned file not found: {path}")
    df = pd.read_csv(path)
    needed = {"id", "split", "domain", "src_eng"} | set(REF_COL.values())
    missing = needed - set(df.columns)
    if missing:
        sys.exit(f"ERROR: aligned file missing columns: {sorted(missing)}")
    # Join on src_eng requires unique source sentences in the aligned file.
    n_dup = df["src_eng"].duplicated().sum()
    if n_dup != 0:
        sys.exit(
            f"ERROR: aligned file has {n_dup} duplicate src_eng values; the "
            f"text-match join would be ambiguous. Stop and investigate."
        )
    return df


def merge_one_output(path, aligned):
    """Merge a single raw output file with its FLORES+ references."""
    fname = os.path.basename(path)
    m = FILENAME_RE.match(fname)
    if not m:
        print(f"  SKIP (name did not match pattern): {fname}")
        return None

    model = m.group("model")
    lang = m.group("lang")
    domain = m.group("domain")
    prompt = m.group("prompt")

    # Tab-separated; quotechar handles quoted Armenian rows.
    out = pd.read_csv(path, sep="\t", quotechar='"')
    if list(out.columns) != ["src_eng", "translation"]:
        print(
            f"  WARNING {fname}: expected columns ['src_eng','translation'], "
            f"got {list(out.columns)}"
        )

    sub = aligned[aligned["domain"] == domain][
        ["id", "split", "domain", "src_eng", REF_COL[lang]]
    ].copy()
    sub = sub.rename(columns={REF_COL[lang]: "reference"})

    if len(out) != len(sub):
        sys.exit(
            f"ERROR {fname}: output has {len(out)} rows but FLORES+ "
            f"{lang}/{domain} has {len(sub)}. Counts must match before joining."
        )

    merged = out.merge(sub, on="src_eng", how="left")

    n_missing = merged["reference"].isna().sum()
    if n_missing != 0:
        sys.exit(
            f"ERROR {fname}: {n_missing} translation rows did not match any "
            f"FLORES+ source sentence. Join is unsafe. Stop and investigate."
        )

    if len(merged) != len(out):
        sys.exit(
            f"ERROR {fname}: join changed row count {len(out)} -> {len(merged)}. "
            f"Possible duplicate src_eng. Stop and investigate."
        )

    merged["source_label"] = model
    merged["lang"] = lang
    merged["prompt"] = prompt
    merged["row_uid"] = (
        merged["lang"] + "_" + merged["split"] + "_" + merged["id"].astype(str)
    )

    return merged[
        [
            "source_label", "lang", "prompt", "domain", "split", "id",
            "row_uid", "src_eng", "reference", "translation",
        ]
    ]


def build_human_rows(aligned):
    """One set of human-reference rows per language (source_label='human')."""
    frames = []
    for lang in TARGET_LANGS:
        h = aligned[
            ["id", "split", "domain", "src_eng", REF_COL[lang]]
        ].copy()
        h = h.rename(columns={REF_COL[lang]: "translation"})
        h["reference"] = h["translation"]
        h["source_label"] = "human"
        h["lang"] = lang
        # Human translations have no prompt condition.
        h["prompt"] = "human"
        h["row_uid"] = h["lang"] + "_" + h["split"] + "_" + h["id"].astype(str)
        frames.append(
            h[
                [
                    "source_label", "lang", "prompt", "domain", "split", "id",
                    "row_uid", "src_eng", "reference", "translation",
                ]
            ]
        )
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", default=str(DEFAULT_ALIGNED))
    ap.add_argument("--outputs_dir", default=str(DEFAULT_OUTPUTS_DIR),
                    help="Directory containing the raw *.out.csv files.")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--include_human", action="store_true", default=True,
                    help="Include human-reference rows as source_label='human'.")
    ap.add_argument("--no_human", dest="include_human", action="store_false")
    args = ap.parse_args()

    aligned = load_aligned(args.aligned)
    print(f"Loaded aligned file: {len(aligned)} rows, "
          f"domains={aligned['domain'].value_counts().to_dict()}")

    paths = sorted(glob.glob(os.path.join(args.outputs_dir, "*.out.csv")))
    if not paths:
        sys.exit(f"ERROR: no *.out.csv files found in {args.outputs_dir}")
    print(f"Found {len(paths)} candidate output files.")

    machine_frames = []
    for p in paths:
        res = merge_one_output(p, aligned)
        if res is not None:
            machine_frames.append(res)
            r = res.iloc[0]
            print(f"  OK {os.path.basename(p)}: {len(res)} rows "
                  f"({r['source_label']}/{r['lang']}/{r['prompt']})")

    if not machine_frames:
        sys.exit("ERROR: no output files matched the expected naming pattern.")

    machine = pd.concat(machine_frames, ignore_index=True)

    frames = [machine]
    if args.include_human:
        human = build_human_rows(aligned)
        frames.append(human)
        print(f"Added human rows: {len(human)} "
              f"({len(human)//len(TARGET_LANGS)} per language)")

    final = pd.concat(frames, ignore_index=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    final.to_csv(args.out, index=False)

    print("\n" + "=" * 70)
    print(f"WROTE {args.out}: {len(final)} rows")
    print("Rows by source_label:", final["source_label"].value_counts().to_dict())
    print("Rows by lang:", final["lang"].value_counts().to_dict())
    print("Rows by prompt:", final["prompt"].value_counts().to_dict())
    print("row_uid unique:", final["row_uid"].is_unique,
          "(note: row_uid repeats across source_label/prompt by design)")
    print("=" * 70)


if __name__ == "__main__":
    main()

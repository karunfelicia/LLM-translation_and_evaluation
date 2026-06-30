#!/usr/bin/env python
# coding: utf-8

import os
from pathlib import Path

import pandas as pd
import time
import requests
from tqdm import tqdm
import re
import subprocess

from carbontracker.tracker import CarbonTracker

# Fill this in for carbon tracking 
CARBON_API_KEY = None

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PIPELINE_ROOT = _SCRIPTS_DIR.parent
DEFAULT_OUTDIR = _PIPELINE_ROOT / "data" / "translation_outputs"
DEFAULT_DATA_DIR = _PIPELINE_ROOT / "data" / "raw"

LANGUAGE_NAMES = {
    'deu': 'German',
    'hye': 'Armenian', 
    'tur': 'Turkish'
}

def main(model, target_lang, domain, file, prompt_condition=None, test_rows=None, outdir=None):
    """
    Main function - reads CSV and calls appropriate model function
    
    Args:
        model: 'llama', 'qwen', or 'nllb'
        target_lang: 'deu', 'hye', or 'tur'
        domain: 'wikibooks', 'wikinews', or 'wikivoyage'
        file: path to CSV file
        prompt_condition: 'basic' or 'meaning_focused' (only for Llama/Qwen, N/A for NLLB)
        test_rows: if set, only process this many rows (for testing)
    """
    df = pd.read_csv(file, encoding='utf-8', sep=',', header=0)
    if test_rows:
        df = df.head(test_rows)

    outdir = Path(outdir or DEFAULT_OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)

    suffix = "_test" if test_rows else ""
    if model == 'llama':
        llama(df, target_lang, domain, prompt_condition, suffix=suffix, outdir=outdir)
    elif model == 'qwen':
        qwen(df, target_lang, domain, prompt_condition, suffix=suffix, outdir=outdir)
    elif model == 'nllb':
        nllb(df, target_lang, domain, suffix=suffix, outdir=outdir)
    else:
        print(f"Unknown model: {model}")


def llama(df, target_lang, domain, prompt_condition, suffix="", outdir=DEFAULT_OUTDIR):
    """Llama 3.1 translation via Ollama"""
    import ollama
    
    output_file = outdir / f"llama_{target_lang}_{domain}_{prompt_condition}{suffix}.out.csv"
    if output_file.exists():
        print(f"Skipping (already exists): {output_file}")
        return
    
    target_lang_name = LANGUAGE_NAMES[target_lang]
    translated = []
    
    use_carbon = CARBON_API_KEY is not None
    if use_carbon:
        tracker = CarbonTracker(
            epochs=len(df['src_eng']), 
            components="gpu",
            api_keys={"electricitymaps": CARBON_API_KEY},
            log_dir=f"carbon_log_llama_{target_lang}_{domain}_{prompt_condition}",
            verbose=0
        )
    
    for line in tqdm(df['src_eng'], desc=f"Llama ({prompt_condition}) -> {target_lang_name}"):
        if use_carbon:
            tracker.epoch_start()
        
        if prompt_condition == 'basic':
            instruction = f"Translate the following text from English to {target_lang_name}."
        elif prompt_condition == 'meaning_focused':
            instruction = f"Translate the following text from English to {target_lang_name}, prioritizing meaning over word-for-word translation."
        else:
            raise ValueError(f"Unknown prompt_condition: {prompt_condition}")
        
        prompt = (
            f"{instruction}\n"
            f"Return only the translation without any additional text.\n"
            f"English: {line}\n"
            f"{target_lang_name}:"
        )
        
        for _attempt in range(5):
            try:
                response = ollama.chat(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama3.1:8b",
                    options={
                        "temperature": 0,
                        "seed": 42,
                        "num_predict": 1024,
                    }
                )
                break
            except Exception as e:
                if _attempt < 4:
                    print(f"Llama request failed (attempt {_attempt + 1}/5): {e}. Restarting Ollama...")
                    _restart_ollama()
                else:
                    raise
        
        txt_trans = response["message"]["content"]
        txt_trans = re.sub(r"\n", " ", txt_trans.strip(), flags=re.DOTALL)
        translated.append(txt_trans)
        
        if use_carbon:
            tracker.epoch_end()
    
    if use_carbon:
        tracker.stop()
    
    translated_df = pd.DataFrame({
        'src_eng': df['src_eng'],
        'translation': translated,
    })
    translated_df.to_csv(output_file, index=False, sep='\t', encoding='utf-8')
    print(f"Saved: {output_file}")


QWEN_OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_OPTIONS = {
    "temperature": 0.7,    # Qwen3 recommended (greedy causes repetition issues)
    "top_p": 0.8,          # Qwen3 recommended for non-thinking mode
    "top_k": 20,           # Qwen3 recommended
    "seed": 42,
    "num_predict": 1024,
    "presence_penalty": 1.5,    # Qwen3 recommended for non-thinking mode
}

def _restart_ollama():
    """Kill any existing ollama process and restart it, then wait until ready."""
    print("Ollama appears to have crashed — restarting...")
    subprocess.run(["pkill", "-f", "ollama serve"], capture_output=True)
    time.sleep(3)
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _i in range(120):
        try:
            if requests.get("http://localhost:11434/api/tags", timeout=2).status_code == 200:
                print(f"Ollama restarted after {_i+1}s")
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("Ollama did not restart within 120 seconds")


def _qwen_chat(prompt, max_retries=5):
    """Call Ollama REST API directly — bypasses Python library version issues."""
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                QWEN_OLLAMA_URL,
                json={
                    "model": "qwen3:8b",
                    "messages": [{"role": "user", "content": prompt}],
                    "think": False,
                    "stream": False,
                    "options": QWEN_OPTIONS,
                },
                timeout=600,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["message"].get("content", "").strip()
            thinking = data["message"].get("thinking", "")
            if not content and thinking:
                content = thinking.strip()
            return re.sub(r"\n", " ", content, flags=re.DOTALL)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if attempt < max_retries - 1:
                print(f"Request failed (attempt {attempt + 1}/{max_retries}): {e}. Restarting Ollama...")
                _restart_ollama()
            else:
                raise


def qwen(df, target_lang, domain, prompt_condition, suffix="", outdir=DEFAULT_OUTDIR):
    """Qwen3 translation via Ollama REST API"""
    output_file = outdir / f"qwen_{target_lang}_{domain}_{prompt_condition}{suffix}.out.csv"
    if output_file.exists():
        print(f"Skipping (already exists): {output_file}")
        return
    
    target_lang_name = LANGUAGE_NAMES[target_lang]
    translated = []
    
    use_carbon = CARBON_API_KEY is not None
    if use_carbon:
        tracker = CarbonTracker(
            epochs=len(df['src_eng']),
            components="gpu",
            api_keys={"electricitymaps": CARBON_API_KEY},
            log_dir=f"carbon_log_qwen_{target_lang}_{domain}_{prompt_condition}",
            verbose=0
        )
    
    for line in tqdm(df['src_eng'], desc=f"Qwen ({prompt_condition}) -> {target_lang_name}"):
        if use_carbon:
            tracker.epoch_start()
        
        if prompt_condition == 'basic':
            instruction = f"Translate the following text from English to {target_lang_name}."
        elif prompt_condition == 'meaning_focused':
            instruction = f"Translate the following text from English to {target_lang_name}, prioritizing meaning over word-for-word translation."
        else:
            raise ValueError(f"Unknown prompt_condition: {prompt_condition}")
        
        prompt = (
            f"{instruction}\n"
            f"Return only the translation without any additional text.\n"
            f"English: {line}\n"
            f"{target_lang_name}:"
        )

        txt_trans = _qwen_chat(prompt)
        translated.append(txt_trans)
        
        if use_carbon:
            tracker.epoch_end()
    
    if use_carbon:
        tracker.stop()
    
    translated_df = pd.DataFrame({
        'src_eng': df['src_eng'],
        'translation': translated,
    })
    translated_df.to_csv(output_file, index=False, sep='\t', encoding='utf-8')
    print(f"Saved: {output_file}")


def nllb(df, target_lang, domain, suffix="", outdir=DEFAULT_OUTDIR):
    """NLLB-200 translation via HuggingFace transformers (similar to mbart pattern)"""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch

    output_file = outdir / f"nllb_{target_lang}_{domain}{suffix}.out.csv"
    if output_file.exists():
        print(f"Skipping (already exists): {output_file}")
        return
    
    NLLB_LANG_CODES = {
        'deu': 'deu_Latn',
        'tur': 'tur_Latn',
        'hye': 'hye_Armn',  
    }
    NLLB_SOURCE_CODE = 'eng_Latn'
    
    target_lang_name = LANGUAGE_NAMES[target_lang]
    
    model_name = "facebook/nllb-200-distilled-1.3B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    translated = []
    
    use_carbon = CARBON_API_KEY is not None
    if use_carbon:
        tracker = CarbonTracker(
            epochs=len(df['src_eng']),
            components="gpu",
            api_keys={"electricitymaps": CARBON_API_KEY},
            log_dir=f"carbon_log_nllb_{target_lang}_{domain}",
            verbose=0
        )
    
    for line in tqdm(df['src_eng'], desc=f"NLLB -> {target_lang_name}"):
        if use_carbon:
            tracker.epoch_start()
        
        tokenizer.src_lang = NLLB_SOURCE_CODE
        inputs = tokenizer(line, return_tensors="pt", truncation=True, max_length=512).to(device)
        target_token_id = tokenizer.convert_tokens_to_ids(NLLB_LANG_CODES[target_lang])
        
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=target_token_id,
            max_new_tokens=512,
            num_beams=4,
            do_sample=False,
            length_penalty=1.0,
        )
        
        txt_trans = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        translated.append(txt_trans)
        
        if use_carbon:
            tracker.epoch_end()
    
    if use_carbon:
        tracker.stop()
    
    translated_df = pd.DataFrame({
        'src_eng': df['src_eng'],
        'translation': translated,
    })
    translated_df.to_csv(output_file, index=False, sep='\t', encoding='utf-8')
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="Model to run: llama, qwen, nllb (default: all)")
    parser.add_argument("--lang", type=str, default=None,
                        help="Target language: deu, hye, tur (default: all)")
    parser.add_argument("--domain", type=str, default=None,
                        help="Domain: wikibooks, wikinews, wikivoyage (default: all)")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Prompt condition: basic, meaning_focused (default: all)")
    parser.add_argument("--test", action="store_true",
                        help="Run in test mode: only process 3 rows per file")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help="Directory for *.out.csv outputs (default: data/translation_outputs/)",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory with reference {lang}_{domain}.csv files (default: thesis_pipeline/data/raw/)",
    )
    args = parser.parse_args()

    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Wait until Ollama is actually ready instead of a fixed sleep
    print("Waiting for Ollama server to start...")
    for _i in range(60):
        try:
            if requests.get("http://localhost:11434/api/tags", timeout=2).status_code == 200:
                print(f"Ollama ready after {_i+1}s")
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Ollama server did not start within 60 seconds")

    models = [args.model] if args.model else ["llama", "qwen", "nllb"]
    target_languages = [args.lang] if args.lang else ["deu", "hye", "tur"]
    prompt_conditions = [args.prompt] if args.prompt else ["basic", "meaning_focused"]
    domains = [args.domain] if args.domain else ["wikibooks", "wikinews", "wikivoyage"]
    data_dir = args.data_dir

    for model in models:
        for target_lang in target_languages:
            for domain in domains:
                filename = f"{target_lang}_{domain}.csv"
                filepath = data_dir / filename

                if not filepath.exists():
                    print(f"Warning: File not found: {filepath}")
                    continue

                test_rows = 3 if args.test else None
                if model == "nllb":
                    print(model + " " + target_lang + " " + domain)
                    main(
                        model, target_lang, domain, str(filepath),
                        test_rows=test_rows, outdir=args.outdir,
                    )
                else:
                    for prompt_condition in prompt_conditions:
                        print(model + " " + target_lang + " " + domain + " " + prompt_condition)
                        main(
                            model, target_lang, domain, str(filepath),
                            prompt_condition, test_rows=test_rows, outdir=args.outdir,
                        )

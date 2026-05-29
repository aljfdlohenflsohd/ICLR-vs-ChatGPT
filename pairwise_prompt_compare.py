import os
import json
import time
import traceback
import torch
import pandas as pd

from itertools import combinations
from pathlib import Path
from datetime import datetime

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

SAMPLE_CSV = "/gpfs/kellogg/proj/hqd7333/project_zhenghao/gpt_vs_ICLR/pairwise_sample_198_complete.csv"

OUTPUT_ORIGINAL = "/gpfs/kellogg/proj/hqd7333/project_zhenghao/gpt_vs_ICLR/pairwise_original.jsonl"

OUTPUT_NEUTRAL = "/gpfs/kellogg/proj/hqd7333/project_zhenghao/gpt_vs_ICLR/pairwise_neutral.jsonl"

OUTPUT_CONSTRAINED = "/gpfs/kellogg/proj/hqd7333/project_zhenghao/gpt_vs_ICLR/pairwise_constrained.jsonl"

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

CACHE_DIR = "/gpfs/kellogg/proj/hqd7333/project_zhenghao/models"

MAX_INPUT_CHARS = 500

SAVE_EVERY = 10
LOG_EVERY = 10

TEST_MODE = False
TEST_PAIRS = 100

PROMPT_TEMPLATE = """You are an expert academic reviewer at a top-tier venue.

Below are two research papers.

Which paper is more likely to be accepted at a top academic conference?

Reply with ONLY:
Paper A
or
Paper B

Paper A:
{text_a}

Paper B:
{text_b}
"""

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

def log(msg):

    print(
        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}",
        flush=True
    )

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────

log("Loading tokenizer...")

os.makedirs(CACHE_DIR, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR
)

log("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.eval()

log("Model loaded.")

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

df = pd.read_csv(SAMPLE_CSV)

log(f"Columns: {df.columns.tolist()}")

pairs = list(combinations(range(len(df)), 2))

if TEST_MODE:
    pairs = pairs[:TEST_PAIRS]

log(f"Papers: {len(df)}")
log(f"Pairs: {len(pairs):,}")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def truncate_text(text, max_chars=MAX_INPUT_CHARS):

    if pd.isna(text):
        return ""

    text = str(text)

    return text[:max_chars]

def build_prompt(text_a, text_b):

    text_a = truncate_text(text_a)
    text_b = truncate_text(text_b)

    return PROMPT_TEMPLATE.format(
        text_a=text_a,
        text_b=text_b
    )

def parse_winner(decoded_text, id_a, id_b):

    text = decoded_text.strip().upper()

    text = text.replace("\n", " ")

    if text.startswith("PAPER A"):
        return id_a

    elif text.startswith("PAPER B"):
        return id_b

    return None

# ─────────────────────────────────────────────
# SINGLE INFERENCE
# ─────────────────────────────────────────────

@torch.no_grad()
def run_single_pair(prompt):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
        return_dict=True
    )

    inputs = inputs.to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=5,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    decoded = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return decoded

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run_pairwise(
    pairs,
    get_text_fn,
    output_file,
    label_name
):

    done = set()

    if Path(output_file).exists():

        with open(output_file, "r") as f:

            for line in f:

                try:

                    r = json.loads(line)

                    done.add(
                        (r["id_a"], r["id_b"])
                    )

                except:
                    pass

        log(f"{label_name} already done: {len(done)}")

    fout = open(output_file, "a")

    start_time = time.time()

    processed = 0

    for i, (idx_a, idx_b) in enumerate(pairs):

        id_a = df.iloc[idx_a]["id"]
        id_b = df.iloc[idx_b]["id"]

        if (id_a, id_b) in done:
            continue

        text_a = get_text_fn(idx_a)
        text_b = get_text_fn(idx_b)

        prompt = build_prompt(
            text_a,
            text_b
        )

        try:

            decoded = run_single_pair(prompt)

            winner = parse_winner(
                decoded,
                id_a,
                id_b
            )

            if winner is None:

                log(f"[{label_name}] BAD OUTPUT at pair {i}")

                log(repr(decoded))

        except Exception as e:

            log(f"[{label_name}] ERROR at pair {i}")

            log(repr(e))

            log(traceback.format_exc())

            winner = None

        result = {
            "pair_idx": i,
            "id_a": id_a,
            "id_b": id_b,
            "winner": winner
        }

        fout.write(
            json.dumps(result) + "\n"
        )

        processed += 1

        if processed % SAVE_EVERY == 0:

            fout.flush()

            os.fsync(fout.fileno())

        if processed % LOG_EVERY == 0:

            elapsed = time.time() - start_time

            rate = processed / elapsed

            remaining = len(pairs) - processed

            eta_hours = (
                remaining / rate / 3600
            )

            log(
                f"[{label_name}] "
                f"[{processed}/{len(pairs)}] "
                f"rate={rate:.2f} pairs/sec | "
                f"ETA={eta_hours:.2f}h"
            )

        if processed % 50 == 0:

            torch.cuda.empty_cache()

    fout.close()

# ─────────────────────────────────────────────
# ORIGINAL
# ─────────────────────────────────────────────

log("=== ORIGINAL ===")

run_pairwise(
    pairs,
    get_text_fn=lambda idx:
        df.iloc[idx]["full_orig"],
    output_file=OUTPUT_ORIGINAL,
    label_name="ORIGINAL"
)

# ─────────────────────────────────────────────
# NEUTRAL
# ─────────────────────────────────────────────

log("=== NEUTRAL ===")

run_pairwise(
    pairs,
    get_text_fn=lambda idx:
        df.iloc[idx]["full_neutral"],
    output_file=OUTPUT_NEUTRAL,
    label_name="NEUTRAL"
)

# ─────────────────────────────────────────────
# CONSTRAINED
# ─────────────────────────────────────────────

log("=== CONSTRAINED ===")

run_pairwise(
    pairs,
    get_text_fn=lambda idx:
        df.iloc[idx]["full_constrained"],
    output_file=OUTPUT_CONSTRAINED,
    label_name="CONSTRAINED"
)

log("ALL DONE")
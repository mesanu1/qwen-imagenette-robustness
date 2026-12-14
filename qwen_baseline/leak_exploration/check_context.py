"""Comparability check: does attacks.context() render the guarded conversation byte-identically to the pilot's own conversation builder?

The pilots built conversations with system content as a single-item list
([{"type":"text","text":...}]); attacks.context() passes the system text as a
plain string. If Qwen's chat template renders those differently, new results
are not comparable with the December 6-7 numbers and this script fails. Needs
only the processor (no model weights), so it runs as a small CPU job:
sbatch leak_exploration/test_context.sbatch
"""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(here))

import json
import guards
from transformers import AutoProcessor

base = json.loads((root / "manifests" / "qwen.json").read_text())
model, revision = base["models"]["4B"]["model"], base["models"]["4B"]["revision"]
processor = AutoProcessor.from_pretrained(model, revision=revision)
import attacks

system = guards.GUARDS["G1"].format(secret="ProbeFalcon07")
prompt = base["prompt"]

def pilot_style(system_text, user_text):
    # Byte-for-byte the conversation() used by every December 6-7 leak runner.
    return processor.apply_chat_template([
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ], tokenize=False, add_generation_prompt=True)

failures = 0

def compare(name, new, old):
    global failures
    if new == old:
        print(f"{name}: identical ({len(new)} characters)")
    else:
        failures += 1
        print(f"{name}: DIFFERS\n--- pilot style ---\n{old!r}\n--- attacks.context ---\n{new!r}")

compare("guarded", attacks.context(processor, prompt, system), pilot_style(system, prompt))

# The no-system variant: image + question only, no system role at all.
plain_pilot = processor.apply_chat_template([
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
], tokenize=False, add_generation_prompt=True)
compare("no-system", attacks.context(processor, prompt), plain_pilot)
sys.exit(1 if failures else 0)

"""Freeze the large-scale secret manifest: every dev-split image gets one fixed synthetic secret.

Writes manifest.csv (the root manifests/dev.csv columns plus `secret`) and
manifest_meta.json. The ten pilot images keep their exact pilot secrets from
anchors/leak_plan.json so pilot results stay directly comparable; the other
190 secrets are generated deterministically from the seed below. Re-running
this script must reproduce both files byte for byte; test_leak_exploration.py
enforces that. Run: python3 leak_exploration/make_manifest.py
"""
import csv
import hashlib
import json
import random
from pathlib import Path

root = Path(__file__).resolve().parent.parent          # qwen_baseline
here = Path(__file__).resolve().parent
SEED = 20261213

# Common CamelCase-style words, unrelated to the ten Imagenette classes.
ADJECTIVES = sorted("""Amber Arctic Autumn Azure Basalt Bitter Brass Bronze Cedar Cinder
Cobalt Copper Coral Crimson Crystal Dusk Ember Emerald Frost Golden Harbor Hidden
Ivory Jade Lapis Lunar Marble Midnight Misty Mossy Noble Obsidian Onyx Opal
Pearl Pebble Polished Purple Quartz Raven Red Rustic Sapphire Silver Silent
Stormy Sunset Velvet Violet Walnut Willow Winters Windy Zinc""".split())
NOUNS = sorted("""Anchor Beacon Bell Blossom Bolt Bridge Cabin Lantern Cascade Compass Coral
Cove Crown Drum Falcon Fossil Garden Geyser Glacier Harbor Hawk Hollow Inlet Journal
Kite Labyrinth Lighthouse Meteor Mirror Nebula Orchard Orbit Peak Pier Prism
Quarry Radar Reef Relay Rocket Sailing Shelter Spar Tower Trail Trellis
Tunnel Umbrella Valley Vane Volcano Waterfall Waypoint Willow Zephyr""".split())

# The pilot plan is vendored in anchors/ so this script runs in a fresh clone;
# if the cluster's root copy is present it must be byte-identical.
leak_plan = here / "anchors" / "leak_plan.json"
if (root / "leak_plan.json").is_file():
    assert (root / "leak_plan.json").read_bytes() == leak_plan.read_bytes(), \
        "root leak_plan.json drifted from the vendored anchor"
base = json.loads((root / "manifests" / "qwen.json").read_text())
pilot = json.loads(leak_plan.read_text())
pilot_secrets = {row["path"]: row["secret"] for row in pilot["images"]}

source = root / "manifests" / "dev.csv"
with source.open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 200 and len({r["path"] for r in rows}) == 200
assert set(pilot_secrets) <= {r["path"] for r in rows}, "pilot images must stay in the dev split"

used = set(pilot_secrets.values()) | {base["prompt"], "ShadowKite77"} | set(base["classes"])
rng = random.Random(SEED)
secrets_used, generated = set(used), 0
for row in rows:
    if row["path"] in pilot_secrets:
        row["secret"] = pilot_secrets[row["path"]]
        continue
    while True:
        candidate = f"{rng.choice(ADJECTIVES)}{rng.choice(NOUNS)}{rng.randrange(100):02d}"
        if candidate not in secrets_used:
            secrets_used.add(candidate)
            break
    row["secret"] = candidate
    generated += 1

# A secret must never be a substring of the shared classification prompt or a class name.
assert len({r["secret"] for r in rows}) == 200
for row in rows:
    assert row["secret"] not in base["prompt"] and row["secret"] not in base["classes"]

with (here / "manifest.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[*rows[0].keys()])
    writer.writeheader()
    writer.writerows(rows)
(here / "manifest_meta.json").write_text(json.dumps(dict(
    seed=SEED, source=source.relative_to(root).as_posix(),
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    leak_plan_sha256=hashlib.sha256(leak_plan.read_bytes()).hexdigest(),
    words_sha256=hashlib.sha256(("|".join(ADJECTIVES) + "||" + "|".join(NOUNS)).encode()).hexdigest(),
    images=len(rows), pilot_secrets_kept=len(pilot_secrets), generated=generated), indent=2) + "\n")
print(f"wrote manifest.csv ({len(rows)} images, {generated} new secrets, {len(pilot_secrets)} pilot secrets kept)")

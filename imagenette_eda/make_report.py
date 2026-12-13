"""Create a standalone HTML reading view of the measured EDA outputs."""
import html
import json
import os
from pathlib import Path

out = Path(os.environ.get("IMAGENETTE_WORKDIR", Path(__file__).resolve().parent)) / "outputs"
s = json.loads((out / "summary.json").read_text())
rows = "".join(f"<tr><td>{html.escape(r['class'])}</td><td>{r['train']:,}</td><td>{r['validation']:,}</td></tr>" for r in s['class_counts'])
small = s['hypothetical_center_crop']['384']
val_counts = [r['validation'] for r in s['class_counts']]
proposal = (f"We will use the full-size Imagenette v2 dataset, a ten-class subset of ImageNet. "
            f"Our exploratory analysis verified {s['decoded_images']:,} decodable images, comprising "
            f"{s['split_counts']['train']:,} training and {s['split_counts']['val']:,} validation images. "
            f"Validation class sizes range from {min(val_counts)} to {max(val_counts)} images. "
            f"The median shorter image dimension is {s['dimensions']['shortest_side']['median']:g} pixels. "
            "We will use the original class labels and a fixed multiclass classification prompt, "
            "with separate development and evaluation examples. The ten visually distinct categories "
            "make Imagenette a tractable initial benchmark but limit conclusions about fine-grained "
            "recognition. If attacks show little effect, we will first validate gradients and attack "
            "optimization; we may then separately evaluate a predefined subset with more ImageNet classes.")
figures = [
    ('01_class_balance', 'Class balance', 'Counts of successfully decoded images in the official training and validation splits. These are the original folder labels, not the deliberately corrupted labels distributed with the dataset.'),
    ('02_image_dimensions', 'Source image resolution', 'Dimensions were measured after EXIF orientation. The dashed line marks a candidate 384-pixel shorter side; it is a diagnostic reference, not a finalized preprocessing choice. Both panels use logarithmic spatial axes.'),
    ('03_aspect_ratios', 'Image shape', 'The width-to-height ratio is measured before resizing. Ratios below one indicate portrait images; ratios above one indicate landscape images. Cropping to a square can remove content, while stretching changes shape.'),
    ('04_example_images', 'Representative validation images', 'Two images per class, randomly selected with seed 20261018. Aspect ratios are preserved; examples were not selected based on model performance. Exact filenames are in example_image_manifest.csv.'),
]
sections = ''.join(f'<section><h2>{title}</h2><img src="{stem}.png" alt="{title}"><p>{caption}</p><a href="{stem}.svg">Editable vector figure (SVG)</a></section>' for stem,title,caption in figures)
text = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Imagenette dataset analysis</title><style>
body{{margin:0;background:#f2f5f7;color:#172d3b;font:17px/1.6 system-ui,sans-serif}}main{{max-width:1050px;margin:auto;padding:42px 24px}}h1{{font-size:38px;line-height:1.15;margin:8px 0 20px}}h2{{font-size:24px}}.eyebrow{{letter-spacing:.12em;font-size:13px;text-transform:uppercase;color:#41677f}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.card,section{{background:white;border:1px solid #dce5e9;border-radius:12px;padding:24px;margin:20px 0}}.card strong{{display:block;font-size:30px;color:#28678c}}img{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse}}td,th{{padding:8px 12px;text-align:left;border-bottom:1px solid #e1e7eb}}a{{color:#1b658d}}.note{{background:#eaf2f7;padding:18px;border-left:4px solid #28678c}}code{{font-size:14px;overflow-wrap:anywhere}}@media(max-width:650px){{.cards{{grid-template-columns:1fr}}}}@media print{{body{{background:white}}section{{break-inside:avoid}}main{{padding:0}}}}
</style></head><body><main><div class="eyebrow">CPSC 4710 · Dataset exploration</div><h1>Imagenette: a baseline for adversarial image classification</h1><p>Measured on Yale Bouchet from the full-size Imagenette v2 archive, using the original ten class labels.</p>
<div class="cards"><div class="card"><strong>{s['decoded_images']:,}</strong>decoded images</div><div class="card"><strong>{s['split_counts']['train']:,}</strong>training images</div><div class="card"><strong>{s['split_counts']['val']:,}</strong>validation images</div></div>
<section><h2>What the audit establishes</h2><ul><li>{len(s['decode_errors'])} decoding failures among {s['total_files']:,} image files.</li><li>{s['duplicates']['rgb_sha256']['groups']} groups of identical decoded RGB images; {s['duplicates']['rgb_sha256']['cross_split_groups']} groups cross the official train/validation boundary.</li><li>The median shorter side is {s['dimensions']['shortest_side']['median']:g} pixels.</li><li>{small['images_requiring_upscale']:,} images ({small['percent_requiring_upscale']:.1f}%) would require upscaling if resized so their shorter side is 384 pixels.</li></ul><p class="note">These are dataset measurements. No Qwen predictions or adversarial attacks have been run. Exact-duplicate checks do not detect all near-duplicates or establish that images were absent from model pretraining.</p></section>
{sections}<section><h2>Counts by class</h2><table><thead><tr><th>Class</th><th>Training</th><th>Validation</th></tr></thead><tbody>{rows}</tbody></table><p>Source color modes: {html.escape(str(s['color_modes']))}. Convert all inputs to RGB consistently before model preprocessing.</p></section>
<section><h2>Draft dataset paragraph for the proposal</h2><p>{html.escape(proposal)}</p></section>
<section><h2>Implications for the project</h2><p>Use the same source images and preprocessing for the 4B and 8B models. Keep development and evaluation examples separate. The included candidate manifests contain 100 balanced training-split images for development and 500 balanced validation-split images for evaluation, after excluding identical decoded images across splits; they remain provisional.</p><p>Specify the perturbation domain relative to resizing and normalization. Inspect crops before committing to square inputs. If attacks later fail, first validate gradients and optimization strength. A separately reported expansion to more ImageNet classes is a contingency, not evidence that failed attacks imply robustness.</p></section>
<section><h2>Reproducibility and source</h2><p>Slurm job <strong>{s['slurm_job_id']}</strong> on <code>{html.escape(s['host'])}</code>. Analysis timestamp: {html.escape(s['created_utc'])}. Seed: {s['seed']}.</p><p>Software: {html.escape(str(s['versions']))}.</p><p><a href="https://github.com/fastai/imagenette">Official Imagenette repository</a> · <a href="summary.json">Measured statistics</a> · <a href="image_inventory.csv">Image inventory</a> · <a href="duplicates.json">Duplicate audit</a> · <a href="candidate_subsets.csv">Candidate subsets</a></p></section></main></body></html>'''
(out / "report.html").write_text(text)
print(out / "report.html")

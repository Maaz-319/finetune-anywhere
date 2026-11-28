# MotifForge: text to SVG motifs on a laptop

MotifForge is Qwen3-1.7B fine-tuned to turn a short design brief into a **single, clean, editable SVG** icon, logo or textile motif. It runs as a 1.1 GB Q4_K_M GGUF in Ollama on a normal laptop with no GPU.

- Model, GGUF and evidence: https://huggingface.co/maaz-319/motifforge-qwen3-1.7b
- Demo video: https://youtu.be/9ARuUyWzKNY
- Showcase entry: [`showcase/qwen-local-hackathon-2026/motifforge/`](../showcase/qwen-local-hackathon-2026/motifforge/README.md)

## Snapshot

| Item | Value |
| --- | --- |
| Task | Design brief to one SVG document |
| Base model | Qwen3 1.7B, Apache-2.0, alias `starter` |
| Method | 4-bit QLoRA with Unsloth, rank 32, alpha 64, 2 epochs |
| Data | D-mix: 1,000 cleaned SVG-Stack captioned rows plus 1,200 original shape and color rows |
| Training | Kaggle free Tesla T4, 29.6 minutes, 4.65 GiB peak VRAM |
| Output | LoRA adapter and Q4_K_M GGUF (1.11 GB) |
| Local runtime | Ollama on CPU, i7-1355U, 16 GB RAM, 9 to 10 tokens per second, 2.2 GB RAM |
| Demo | Gradio app on localhost |

## Results on held-out prompts

| Set | Model | Valid SVG | Finished | Blank | Color match | Mean SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Project briefs (20) | base | 95.0% | 95.0% | 5.0% | 0.798 | n/a |
| Project briefs (20) | tuned | **100%** | **100%** | **0.0%** | **0.933** | n/a |
| Synthetic held-out (60) | base | 98.3% | 98.3% | 3.3% | 0.807 | 0.642 |
| Synthetic held-out (60) | tuned | **100%** | **100%** | **0.0%** | **0.949** | **0.959** |
| Real held-out (60) | base | 88.3% | 95.0% | 1.7% | 0.925 | 0.596 |
| Real held-out (60) | tuned | **95.0%** | 95.0% | **0.0%** | 0.746 | 0.428 |

Greedy decoding, identical settings for both models, prompts checked for overlap with training data.

## Why this task

Apparel, signage and logo work needs vector art that scales to any print size. Most image generators output PNGs, which pixelate when enlarged, and tracing tools produce noisy outlines. MotifForge writes a compact SVG directly from the brief: named shapes, real hex colors, few elements, editable in Inkscape or Illustrator.

## Train it

1. Attach the D-mix data (`train.jsonl`, `valid.jsonl`, `eval.jsonl`, `eval_prompts.jsonl`, `eval_synth.jsonl`) as a Kaggle dataset.
2. Import [`train_dmix.ipynb`](train_dmix.ipynb) on Kaggle, enable GPU T4 and Internet, and add an `HF_TOKEN` secret if you want the notebook to upload results.
3. Run all cells.

The notebook is self-contained. It records base answers, trains, records tuned answers on the same held-out prompts, scores three sets, saves side-by-side renders, exports a Q4_K_M GGUF and uploads everything to Hugging Face.

Re-score a downloaded evidence folder without a GPU:

```bash
python motifforge/rescore_evidence.py <unzipped-evidence-dir> outputs/rescored
```

## Metrics

| Metric | What it shows |
| --- | --- |
| Valid SVG | well-formed XML, `svg` root, viewBox, no scripts, images, text or external links |
| Finished | the answer reached `</svg>` |
| Blank | renders, but almost no visible ink |
| Color match | share of colors named in the prompt that appear in the SVG, within a small RGB distance |
| SSIM | pixel similarity to a reference drawing, where one exists |

## Run locally with Ollama

```bash
hf download maaz-319/motifforge-qwen3-1.7b --exclude "adapter/*" --local-dir motifforge-model
cd motifforge-model
ollama create motifforge -f Modelfile
ollama run motifforge "A polka dot repeat tile with coral dots and cream gaps on a warm white background."
```

Measure speed and RAM on your machine:

```bash
python motifforge/benchmark_local.py --model motifforge --limit 5
```

## Demo

```bash
python motifforge/app.py --model motifforge --max-new-tokens 1800
```

Open http://127.0.0.1:7860. The app sends the brief to local Ollama, validates the SVG, renders a preview at any size up to 2048 px, and offers the SVG for download.

## Data and attribution

- SVG-Stack captioned subset: `JackertheHacker/svg-stack-qwen-captioned-subset`, derived from StarVector's `starvector/svg-stack`. The team confirmed with the hackathon organizers that both may be used for training and release. Credit StarVector (https://github.com/joanrod/star-vector).
- Shape and color rows: original, code-generated, MIT.
- The 20 project briefs in `eval_prompts_motifs.jsonl` were written for this project.
- Base model: Qwen3, Apache-2.0. Training: Unsloth and TRL. Runtime: Ollama.

## Team

- Maaz: training, evaluation, submission
- Ahmad: data pipeline and validation
- Waleed: local inference, demo, video, documentation

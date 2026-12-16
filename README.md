# HalLoc / Qwen hallucination prediction

## Setup
Python 3.10 or 3.11. Create a virtual environment and install requirements. On Great Lakes load your available Python/CUDA modules as needed; verify `python -c 'import torch; print(torch.cuda.is_available())'` inside a GPU allocation. Set HF_HOME to a large writable cache. The Slurm partition/account and GPU type must match your allocation; add `--account=YOUR_ACCOUNT` when submitting.

## Data
Official sources: https://github.com/dbsltm/cvpr25_halloc and https://huggingface.co/datasets/uunicee/HalLoc . Download annotation JSON and referenced images (Visual Genome / COCO as appropriate). The extractor expects a JSON list or JSONL with id, image_id, prompt, hallucinated_text, annotations (category -> nested objects containing char_index strings start:end). This follows the repository's documented schema; actual downloaded files have not been inspected. Normalize them if different. Image IDs must match unique filename stems or names. Do not silently drop missing images. Check several annotated substrings manually to verify whether end offsets are exclusive (default) or inclusive (--inclusive-end). Use caption/instruction samples first; VQA can have almost entirely positive tokens. Keep data from different tasks identifiable in separate runs.

## Run
```
python -m venv ~/halloc-venv
source ~/halloc-venv/bin/activate
pip install -r requirements.txt
python extract.py --annotations data.json --images images --limit 5 --out smoke
sbatch --account=YOUR_ACCOUNT extract.sbatch data.json images 200 features
# after verifying pilot, extend the same deterministic subset:
sbatch --account=YOUR_ACCOUNT extract.sbatch data.json images 3000 features
python evaluate.py --features features --out results --mlp
```
Local CPU smoke: add `--device cpu`; this is slow and requires substantial RAM. CUDA recommended. Copy feature directory to local machine using scp or rsync. Evaluation needs no GPU. Full hidden vectors are stored in float16; evaluation converts to float32 and may need several GB RAM. Each sample is cached separately; use a new output directory if changing model/settings/data. Do not run concurrent jobs writing the same directory.

## Method
Teacher-forced response IDs are appended to the processor-generated assistant prefix. Logits and hidden states at position t-1 predict token t. Response token offsets are aligned by character overlap. Verify response boundary tokenization and offset convention on actual examples before the main run. Visual ablation uses a text-only prompt, which also changes sequence positions; interpret divergence accordingly. Features: max probability, top-two margin, entropy, JS divergence, actual token probability, middle and final hidden vectors. Candidate experiment includes actual-token probability; strict experiments exclude it. Image-group splits 70/15/15, threshold tuned on validation F1. Category recall and onset recall are reported; onset means first token of a contiguous annotated span, not independently segmented semantic claims. No claim-level semantic segmentation is implemented. HalLoc contains injected hallucinations, so results are not evidence of prospective performance on freely generated Qwen responses. No results are fabricated.

## Outputs
metrics.csv, categories.csv, splits.json, PR plot, fitted models and per-token predictions. Report test prevalence from predictions. Pilot timing should determine final sample size and wall time. Start with 200, then 3000–5000 if resources allow. The real model/data integration is untested in the authoring environment.

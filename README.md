# VLM_Quant_SmoothQuant

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `method (not a classified function)` |
| Learning paradigm (method) | post-training quantisation (no training) |
| weights_origin | workshop (trained here) |
| evidence_level | smoke (fitted here) |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | fitted on the normal training data (no gradient training) |
| Data | synthetic Sort-of-CLEVR scenes, Qwen2.5-VL 3B |
| Verdict | **pass** - closer to the unquantised model than plain rounding |
| Metric | KL to the unquantised model (lower is better) = **0.1226** (reference: chance / trivial baseline = 1.6354) |
| Compute | 0.017 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |


## Notes

SmoothQuant (Xiao et al. 2023), own PyTorch code, alpha 0.5: 8-bit weights per channel and 8-bit activations with one static scale per layer input; Qwen/Qwen2.5-VL-3B-Instruct; reference = 8-bit weights and activations without smoothing; accuracy on 200 questions: unquantised 0.775, reference 0.575, method 0.770; model size 7.51 GB in 16 bit -> 4.74 GB (computed, image encoder and embeddings stay in 16 bit); seed 777

## Method and Workshop deviations

See the docstring at the top of `code/quant_vlm.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/quant_vlm.py --model smoothquant
python - <<'EOF'
import json; print(json.load(open("runs/quant_smoothquant/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.

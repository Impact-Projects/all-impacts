# LMDD Stack — Project Design

## Context
- **Model under test**: LLaVA-1.5-7B, loaded 8-bit (`load_in_8bit=True`) via `llava-hf/llava-1.5-7b-hf`
- **Hardware target**: Single T4 (15 GB VRAM) — 8-bit keeps usage ~7–8 GB leaving headroom for hooks
- **Agent**: OpenCode + DeepSeek V4 Flash
- **Rule**: Build everything first. No testing mid-build. No stubs — every function must be fully implemented.

---

## File Structure

```
project/
├── model.py                  # LLaVA load + hook registration + custom generate()
├── core/
│   ├── pipeline.py           # Wires all 5 components; defines execution order
│   ├── MAD/                  # Populated by copying from cloned MAD repo (see MAD section)
│   ├── ARA/
│   │   └── ara.py            # Attention Re-Alignment (hook-based, inference-time)
│   ├── LIME/
│   │   └── lime.py           # LRP-based KV-cache boost (inference-time)
│   ├── IRIS/
│   │   ├── iris.py           # RVG scoring + DPO loss (L_DPO + L_cvp)
│   │   └── train.py          # RLHF-V data loading + SFT warmup + DPO training (LoRA)
│   └── AVCR/
│       └── avcr.py           # Check-Reason-Fold context loop (inference-time)
└── benchmark/
    ├── runners.py            # run_pope() + run_chair() + run_mme() — all 3 in one file
    └── run_all.py            # Orchestrates all 3 benchmarks → results.json
```

**Total: 9 files** (excluding MAD which comes from the cloned repo).

---

## Data Requirements (download before running)

| Data | Source | Used by |
|------|--------|---------|
| RLHF-V dataset (5.7k samples) | `huggingface.co/datasets/HalfMoon/RLHF-V-Dataset` | IRIS/train.py |
| COCO val2014 images | `images.cocodataset.org/zips/val2014.zip` | CHAIR, POPE |
| COCO val2014 annotations | `annotations_trainval2014.zip` | CHAIR |
| POPE annotation files | `github.com/AoiDragon/POPE/tree/main/output/coco` | POPE |
| MME benchmark files | `github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation` | MME |

Set these paths as constants at the top of each relevant file.

---

## Component Specs

### `model.py`

Responsibilities:
- Load `llava-hf/llava-1.5-7b-hf` with `BitsAndBytesConfig(load_in_8bit=True)`
- Load `LlavaProcessor` and tokenizer from same checkpoint
- Register ARA forward hooks (called by `ara.py` — pass hook handles back)
- Expose `custom_generate(input_ids, pixel_values, max_new_tokens, pipeline_ctx)` that:
  - Runs generation token-by-token in a loop
  - At each step: calls MAD logit intervention before sampling
  - After each token: calls AVCR context monitor
- Return: `model`, `processor`, `hook_handles` dict

LLaVA-1.5-7B architecture for hook targeting:
- `model.model.layers[0..31]` — 32 transformer decoder layers
- `model.model.layers[i].self_attn` — attention module per layer
- Image tokens occupy positions `[1 .. 257]` in the input sequence (256 CLIP tokens + BOS); text tokens follow

---

### `core/ARA/ara.py`

**Paper**: "Attention Re-Alignment in Multimodal Large Language Models via Intermediate-Layer Guidance", Nature Scientific Reports, Mar 2026.

**Algorithm**:

1. **Identify image-centric heads**: For each head `h` in each layer `l`, compute mean attention weight to image token positions across a calibration batch. Heads where `mean_attn_to_image > threshold (0.3)` are image-centric. Store as `image_heads: Dict[layer_idx, List[head_idx]]`.

2. **Monitoring hook (layers 0–7, read-only)**:
   - Register `forward_hook` on `model.model.layers[0..7].self_attn`
   - At each hook call: extract `attn_weights` tensor `[batch, heads, seq, seq]`
   - For each image-centric head: compute
     - `peak = attn_weights[:, h, :, image_positions].max(dim=-1).values.mean()`
     - `entropy = -sum(p * log(p+1e-9))` over image position dimension
   - Store `(layer_idx, head_idx, peak, entropy)` in `ara_ctx` dict passed through `pipeline_ctx`

3. **Layer selection** (confidence-aware):
   - After monitoring pass, select layers where `peak > peak_threshold (0.1)` AND `entropy < entropy_threshold (2.0)`
   - These are the "informative layers" — aggregate their attention maps by mean-pooling

4. **Intervention hook (layers 25–31)**:
   - Register `forward_hook` on `model.model.layers[25..31].self_attn`
   - At hook call: for image-centric heads in this layer, retrieve aggregated attention map from step 3
   - Scale up image-position attention logits: `attn_weights[:, h, :, image_positions] *= amplification_factor (2.0)` before softmax
   - Re-normalize via softmax so weights sum to 1
   - Return modified `attn_weights`

**Hooks**: Use `register_forward_hook`. Do NOT modify model weights.

---

### `core/LIME/lime.py`

**Paper**: "Mitigating Multimodal LLMs Hallucinations via Relevance Propagation at Inference Time", arXiv 2605.01766, May 2026.

**Algorithm**:

1. **LRP backward pass**: After the forward pass computes logits for the next token, run LRP backward from the output logit of the predicted token through the transformer layers.
   - LRP rule: for each layer `l`, relevance propagates as `R_i^(l) = sum_j (a_i * W_ij / sum_k a_k * W_kj) * R_j^(l+1)` (standard LRP-0 rule)
   - Compute total relevance accumulated at visual token positions: `R_v = sum(R[image_positions])`
   - Compute total relevance at text positions: `R_t = sum(R[text_positions])`

2. **Imbalance detection**:
   - `visual_ratio = R_v / (R_v + R_t + 1e-9)`
   - If `visual_ratio < balance_threshold (0.3)` → visual tokens underweighted → apply boost

3. **KV-cache boost**:
   - Access the past_key_values cache
   - For visual token positions in every layer's KV cache:
     - `past_key_values[l][0][:, :, image_positions, :] *= boost_factor`  (keys)
     - `past_key_values[l][1][:, :, image_positions, :] *= boost_factor`  (values)
   - `boost_factor = 1.0 + (balance_threshold - visual_ratio) * scale (2.0)`  — proportional to deficit
   - This increases visual token influence on subsequent token generation without changing parameters

**Integration note**: LIME runs its LRP backward pass on the same forward step as normal generation. It operates on layers 8–24 (semantic encoding zone where visual relevance dilutes). Run LIME after ARA monitoring (layers 0–7) completes but before ARA intervention (layers 25–31).

---

### `core/MAD/` — populated from cloned repo

The MAD authors released code. The agent must:
1. Explore the cloned repo root — identify all files relevant to inference (decoding logic, modality weighting, contrastive branch computation). Exclude training scripts, evaluation harnesses, README, requirements, and any demo/notebook files.
2. Copy only the relevant source files into `core/MAD/`.
3. Fix any import paths broken by the move (the files now live under `core/MAD/`, not the repo root).
4. Expose a clean entry point: `from core.MAD import MAD` must work, where `MAD` is a class with a `query_modality_weights(model, inputs)` method and an `apply(logits, pipeline_ctx)` method matching the pipeline contract below.

**Paper reference for validation**: arXiv 2601.21181. The core equation the copied code must implement:
- `α_m = γ * w_m` (γ=2.5)
- `logit_CD(y_t) = logit_full + α_v * (logit_full - logit_no_vision)`

If the repo implements this differently from the paper spec, follow the repo — it is the authoritative implementation.

---

### `core/IRIS/train.py`

Contains everything needed for offline IRIS training: RLHF-V data loading, preference pair generation, SFT warmup, and DPO training loop. This file is only ever run once before benchmarking — it has no role at inference time.

**Data loading** (top of file):
- `load_rlhf_v()`: loads `HalfMoon/RLHF-V-Dataset` via HuggingFace `datasets`. Returns list of `{image, question, chosen}` dicts.
- `generate_preference_pairs(model, ref_model, processor, samples, K=5)`: for each sample, samples K responses at temperature=0.7, computes RVG score for each (calls `iris.py`), returns `{image, question, chosen: y_w, rejected: y_l, pixel_values, noisy_pixel_values}`.
- `IRISDataset(Dataset)`: wraps preference pairs list, returns `{input_ids, pixel_values, noisy_pixel_values, chosen_ids, rejected_ids, attention_mask}`.

**Stage 1 — SFT warmup**:
- LoRA on LLaVA-1.5-7B: `r=16, lora_alpha=32, target_modules=["q_proj","v_proj"], lora_dropout=0.05`
- 1 epoch on RLHF-V `chosen` responses, cross-entropy on response tokens only
- LR=`2e-5`, AdamW, effective batch 16 (batch 4 × grad accum 4)
- Save → `iris_sft.pt`

**Stage 2 — DPO (2 rounds)**:
- Load SFT checkpoint as `π_θ`, frozen copy as `π_ref`
- Generate on-policy preference pairs via `generate_preference_pairs()`
- Loss: `L = L_DPO + λ * L_cvp` (implementations in `iris.py`)
- LR=`5e-7`, β=0.1, 2 epochs per round
- After round 1: copy `π_θ → π_ref`, regenerate pairs, run round 2
- Save → `iris_final.pt`

**T4 memory**: `π_ref` stays on CPU; move batch to GPU for ref forward pass only. `torch.cuda.empty_cache()` after each batch.

---

### `core/AVCR/avcr.py`

**Paper**: "Analyzing Reasoning Consistency in Large Multimodal Models under Cross-Modal Conflicts", arXiv 2601.04073, Jan 2026.

**Algorithm — Check-Reason-Fold loop**:

AVCR wraps the generation loop. Instead of generating freely, it monitors the context and interrupts at reasoning nodes.

**Reasoning node detection**:
- After each generated token, check if the last 5 tokens contain any of these trigger strings: `"because"`, `"therefore"`, `"since"`, `"however"`, `"but"`, `"?"` (end of self-questioning)
- If triggered → fire Check phase

**CHECK phase**:
- Construct a verification query: `"Looking at the image again, is the following statement correct: [last_sentence_of_context]? Answer yes or no."`
- Run one forward pass (greedy, max 5 tokens)
- If answer starts with `"no"` → fire REASON phase

**REASON phase**:
- Construct re-grounding prompt: `"Based strictly on what you can see in the image, correct the previous statement."`
- Generate corrected statement (max 50 tokens)
- Replace the erroneous sentence in context with corrected version

**FOLD phase** (fires after REASON, or every 200 tokens):
- Compress the reasoning history into a clean summary:
  - Prompt: `"Summarize the confirmed facts from this reasoning so far, removing any retracted statements: [context]"`
  - Generate summary (max 100 tokens)
  - Replace full context history with this summary
- This prevents error accumulation across turns

**Integration**: AVCR wraps `model.custom_generate()`. It calls the base generation in chunks (up to next reasoning node), then fires Check-Reason-Fold, then continues.

---

### `core/pipeline.py`

Wires all 5 components with the correct execution order enforced by `pipeline_ctx`.

```python
class LMDDPipeline:
    def __init__(self, model, processor, ara, lime, mad, avcr):
        ...

    def generate(self, image, question, max_new_tokens=256):
        # 1. Prepare inputs
        inputs = processor(image, question, return_tensors="pt").to("cuda")
        pipeline_ctx = {}

        # 2. Extract MAD modality weights BEFORE any ARA intervention
        pipeline_ctx["mad_weights"] = mad.query_modality_weights(model, inputs)

        # 3. ARA monitoring hooks on layers 0-7 are ALREADY registered (read-only)
        #    They populate pipeline_ctx["ara_ctx"] automatically during forward pass

        # 4. Register ARA intervention hooks on layers 25-31
        ara.register_intervention_hooks(model, pipeline_ctx)

        # 5. Run AVCR-wrapped generation
        #    Inside each generation step:
        #      - LIME runs LRP backward on layers 8-24, boosts KV cache if needed
        #      - ARA intervention fires on layers 25-31 (hook active)
        #      - MAD applies logit weighting using pre-stored pipeline_ctx["mad_weights"]
        output_ids = avcr.generate(
            model, inputs, max_new_tokens,
            lime=lime,
            mad=mad,
            pipeline_ctx=pipeline_ctx
        )

        # 6. Remove ARA intervention hooks
        ara.remove_intervention_hooks()

        return processor.decode(output_ids[0], skip_special_tokens=True)
```

**Conflict resolutions enforced here**:
- MAD weights extracted before ARA intervention (step 2 before step 4)
- LIME boost applies only if ARA visual amplification was insufficient (LIME checks `pipeline_ctx["ara_amplified"]` flag; if True and `visual_ratio > 0.25`, LIME skips)
- AVCR interruption threshold is adaptive: skip interruption if `pipeline_ctx["mad_weights"]["w_v"] > 0.7` (model already confident about visual grounding)

---

### `benchmark/runners.py`

All three benchmark runner functions live here. `run_all.py` imports from this single file.

**`run_pope(pipeline, coco_img_dir, pope_annotation_dir)`**:
- Loads 3 annotation files: `coco_pope_random.json`, `coco_pope_popular.json`, `coco_pope_adversarial.json`
- Each entry: `{"image": "COCO_val2014_XXXXXX.jpg", "text": "Is there a X?", "label": "yes"/"no"}`
- For each entry: run `pipeline.generate(image, question, max_new_tokens=5)`, extract yes/no from output
- Metrics per split: accuracy, precision, recall, F1 (binary, "yes" = positive class)
- Returns `{"random": {...}, "popular": {...}, "adversarial": {...}}`

**`run_chair(pipeline, coco_img_dir, coco_ann_dir)`**:
- Randomly sample 500 images from COCO val2014
- Load `instances_val2014.json` for ground-truth object names per image
- For each image: generate caption with `pipeline.generate(image, "Describe this image in detail.", max_new_tokens=128)`
- Match mentioned words against COCO 80-class list + synonym dict (hardcode the 80-entry synonym dict in this file)
- `CHAIR_I = mean over images of (hallucinated_objects / total_mentioned_objects)`
- `CHAIR_S = sentences_with_any_hallucination / total_sentences`
- Returns `{"CHAIR_I": float, "CHAIR_S": float}`

**`run_mme(pipeline, mme_dir)`**:
- 4 subsets: `existence`, `count`, `position`, `color` — each under `{mme_dir}/{subset}/`
- Each subset has images + `{subset}.txt` with tab-separated `image_name\tquestion\tanswer`
- For each entry: run `pipeline.generate(image, question, max_new_tokens=5)`, extract yes/no
- Score = correct answers out of 60 per subset
- Returns `{"existence": int, "count": int, "position": int, "color": int, "total": int}`

---

### `benchmark/run_all.py`

```python
import json
from model import load_model
from core.pipeline import LMDDPipeline
from core.ARA.ara import ARA
from core.LIME.lime import LIME
from core.MAD import MAD
from core.AVCR.avcr import AVCR
from benchmark.runners import run_pope, run_chair, run_mme

COCO_IMG_DIR = "./data/val2014"
POPE_ANN_DIR = "./data/pope"
MME_DIR = "./data/MME_Benchmark_release"
IRIS_CHECKPOINT = "./iris_final.pt"  # set None to benchmark vanilla LLaVA

model, processor, hook_handles = load_model(iris_checkpoint=IRIS_CHECKPOINT)
pipeline = LMDDPipeline(model, processor, ARA(model), LIME(), MAD(), AVCR())

results = {}

print("Running POPE...")
results["pope"] = run_pope(pipeline, COCO_IMG_DIR, POPE_ANN_DIR)
with open("results.json", "w") as f: json.dump(results, f, indent=2)

print("Running CHAIR...")
results["chair"] = run_chair(pipeline, COCO_IMG_DIR, "./data/annotations")
with open("results.json", "w") as f: json.dump(results, f, indent=2)

print("Running MME...")
results["mme"] = run_mme(pipeline, MME_DIR)
with open("results.json", "w") as f: json.dump(results, f, indent=2)

print("Done. results.json saved.")
```

---

## Execution Order

### Phase 1 — IRIS Training (offline, do once before benchmarking)
```
python -c "from core.IRIS.train import train_iris; train_iris()"
```
Saves `iris_sft.pt` → `iris_final.pt`. Skippable if you want to benchmark vanilla LLaVA first.

### Phase 2 — Full Benchmark Run
```
python benchmark/run_all.py
```
Runs POPE → CHAIR → MME in sequence. Saves `results.json`.

---

## Implementation Rules for the Agent

1. Every function must be fully implemented. No `pass`, no `raise NotImplementedError`, no `# TODO`.
2. All math must exactly match the paper equations specified above. Variable names should match paper notation where possible (`α_m`, `w_m`, `R_v`, `γ`, `β`).
3. `pipeline.py` must enforce the MAD-before-ARA-intervention ordering as specified. This is not optional.
4. LIME's KV boost must only fire when `visual_ratio < 0.3` AND `pipeline_ctx.get("ara_amplified", False)` is False or insufficient.
5. AVCR interruption must be skippable when `pipeline_ctx["mad_weights"]["w_v"] > 0.7`.
6. All benchmark runners must write intermediate results to `results.json` after each benchmark completes (not just at the end) so a crash mid-run doesn't lose data.
7. `model.py` must expose `hook_handles` so hooks can be cleanly removed and re-registered per call.
8. LoRA in IRIS training — do NOT fine-tune the vision encoder. LoRA targets `q_proj` and `v_proj` in the LLM backbone only.
9. `π_ref` in IRIS DPO must stay frozen. Load it as a separate model instance with `requires_grad=False` on all parameters.
10. Use `torch.bfloat16` for LoRA adapters during IRIS training; base model stays in 8-bit.

---

## Baseline Numbers to Beat (published, same model LLaVA-1.5-7B)

| Benchmark | Metric | Vanilla baseline |
|-----------|--------|-----------------|
| POPE random | F1 | ~87.9 |
| POPE popular | F1 | ~86.1 |
| POPE adversarial | F1 | ~84.2 |
| CHAIR_I | ↓ lower better | ~8.1 |
| CHAIR_S | ↓ lower better | ~15.6 |
| MME existence | score /60 | ~55 |
| MME count | score /60 | ~43 |
| MME position | score /60 | ~40 |
| MME color | score /60 | ~52 |

Your combined stack should improve on all of these.
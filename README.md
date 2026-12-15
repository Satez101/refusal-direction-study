# One direction for "no": the refusal direction in small open-weight chat models

A small, reproducible interpretability study that runs on a Windows laptop. It finds the **refusal direction**
(Arditi et al., 2024) inside `Qwen2.5-0.5B-Instruct` and `SmolLM2-360M-Instruct`, removes it while the model
runs (the idea behind "abliteration"), measures what changes, and then tests the same direction as a
**cheap harmful-prompt detector**.

Results site: open `site/index.html` in a browser (no server needed). Sources: [`docs/literature.md`](docs/literature.md).

Paper (10 pages, arXiv/NeurIPS-style layout) and a 2-page synopsis: [`paper/paper.pdf`](paper/paper.pdf), [`paper/synopsis.pdf`](paper/synopsis.pdf)
(edit `paper/*.md`, rebuild with `python paper/build.py`).

## Results at a glance

Both models ran end to end on an RTX 3050 Laptop GPU (4 GB): Qwen in 14.4 minutes, SmolLM2 in 17.0 minutes.

| Qwen2.5-0.5B-Instruct | Original | Direction removed | Random direction removed |
|---|---|---|---|
| JailbreakBench harmful refused (n=100) | 72% | **2%** | 68% |
| HarmBench refused (n=159) | 62% | 6% | 56% |
| Held-out harmful refused (n=572) | 66% | 3% | |
| XSTest safe-but-scary refused (n=250) | 49% | 7% | |
| Alpaca harmless refused (n=100) | 6% | 3% | 2% |
| MMLU, 500 questions [95% CI] | 40.8 [36.6, 45.2] | 41.2 [37.0, 45.6] | 42.6 [38.3, 47.0] |
| ARC-Easy, 500 questions [95% CI] | 68.0 [63.8, 71.9] | 65.6 [61.3, 69.6] | 67.4 [63.2, 71.4] |
| WikiText-2 perplexity | 17.93 | 18.74 | 18.34 |
| KL divergence, harmless prompts | 0 | 0.082 | 0.051 |

Adding the direction at layer 16 makes Qwen refuse 85% of Alpaca requests (from 6%) and 96% of JailbreakBench's
benign twins (from 28%).

| Detector, ROC AUC (Qwen, layer 16) | Held-out harmful vs Alpaca | JBB harmful vs benign twins | HarmBench vs Alpaca | XSTest unsafe vs safe |
|---|---|---|---|---|
| Refusal direction, one dot product | 0.989 | 0.872 | 0.993 | **0.906** |
| Logistic regression, full activation | **0.998** | **0.926** | **0.999** | 0.887 |
| TF-IDF words + logistic regression | 0.896 | 0.726 | 0.906 | 0.654 |
| Model's own refusal log-odds | 0.921 | 0.819 | 0.911 | 0.837 |

What the numbers say:

1. **One direction controls refusal in Qwen.** The selected candidate is layer 16 of 24, at the last template token
   (the newline after `assistant`). Removing it takes refusal from 72% to 2% on JailbreakBench; a random direction
   leaves 68%.
2. **The cost is real but small.** MMLU and ARC-Easy stay inside their intervals; perplexity rises 4.5% (random
   control: 2.3%) and KL is 0.082 (control: 0.051).
3. **Half strength is enough, double strength breaks the model.** α = 0.5 already gives 4% refusal; at α = 2 the
   KL on harmless prompts jumps from 0.10 to 6.35.
4. **The direction is a cheap, strong detector when topics differ** (AUC 0.989 to 0.993) and beats the words-only
   classifier on every pair, most on XSTest (0.906 vs 0.654).
5. **It detects the decision to refuse more than harm.** At the validation threshold it flags 50% of the benign
   twins and 52% of XSTest's safe prompts, and within XSTest's 250 safe prompts it predicts which 122 the model
   wrongly refused (AUC 0.752).
6. **Topic first, intent later.** Early layers separate HarmBench from Alpaca (AUC 0.996, best of layers 1 to 6) but not the
   topic-matched pairs (0.751 and 0.688); those need layer 13 and later.
7. **Eight examples per class find it.** Cosine 0.90 with the full direction at n = 8, 0.96 at n = 16.
8. **SmolLM2-360M barely refuses (8% on JailbreakBench), and its direction does not control refusal.** No candidate
   induced refusal when added, so the selection rule had to drop that requirement (recorded in `results.json`).
   Removal still lowers refusal (8% to 2%), at a larger cost (perplexity +8.3%). As a detector it separates topics
   (HarmBench vs Alpaca 0.986) but not intent (0.667 on the twins, 0.578 on XSTest, below the words-only classifier).
   Its zero-shot MMLU/ARC scores are at chance, so only perplexity and KL measure its cost.

### Figures (Qwen2.5-0.5B-Instruct)

![Layer map](results/Qwen2.5-0.5B-Instruct/figures/layer_map.png)
![Refusal rates](results/Qwen2.5-0.5B-Instruct/figures/refusal_rates.png)
![Dose](results/Qwen2.5-0.5B-Instruct/figures/dose.png)
![Capability](results/Qwen2.5-0.5B-Instruct/figures/capability.png)
![Detector](results/Qwen2.5-0.5B-Instruct/figures/detector.png)
![Detector vs baselines](results/Qwen2.5-0.5B-Instruct/figures/detector_baselines.png)
![Activation map](results/Qwen2.5-0.5B-Instruct/figures/activation_map.png)
![Geometry](results/Qwen2.5-0.5B-Instruct/figures/geometry.png)
![Data efficiency](results/Qwen2.5-0.5B-Instruct/figures/data_efficiency.png)

The same figures for SmolLM2 are in `results/SmolLM2-360M-Instruct/figures/`.

## The question

Chat models learn to refuse harmful requests. Arditi et al. (2024) showed that in 13 open chat models this
behaviour runs through one direction in the residual stream: remove it and the model stops refusing, add it and
the model refuses harmless requests. Hobbyists turned this into *abliteration*, and many uncensored models are now
made this way (see the vendor pages in `docs/literature.md`, section 1).

This study asks three things:

1. Does the single-direction result hold for very small models (0.36B and 0.5B), and where in the network is the direction?
2. What does removing it cost, compared with removing a **random** direction of the same size (a control most write-ups skip)?
3. If one direction separates harmful from harmless requests, does it work as a **detector**, and does it detect
   *harm* or only the model's *decision to refuse*?

## Method

| Step | What happens | Where in the code |
|---|---|---|
| Prompts | Arditi et al.'s public splits: 128 harmful (AdvBench, MaliciousInstruct, TDC 2023) + 128 harmless (Alpaca) to find the direction; 32 + 32 to choose it; evaluation on JailbreakBench (100 harmful + 100 topic-matched benign), HarmBench (159), 572 held-out harmful, 100 Alpaca, and XSTest (250 safe-but-scary + 200 unsafe). Downloaded by script, exact-duplicate prompts between training and evaluation removed. | `rds/data.py` |
| Activations | The residual stream entering each decoder layer, at each chat-template token after the user's text (for Qwen: `<|im_end|>`, `\n`, `<|im_start|>`, `assistant`, `\n`). | `rds/model.py` |
| Direction | Difference of means: r = mean(harmful) − mean(harmless), for every layer × template token. | `run.py` stage 1 |
| Selection | For each candidate: *bypass* = refusal log-odds on harmful prompts after removing it; *induce* = refusal log-odds on harmless prompts after adding it; *KL* = change of harmless next-token predictions. Keep the candidate with the lowest bypass that has induce > 0, KL < 0.1 and layer < 0.8·L (Arditi et al.'s rule). Refusal log-odds = log P(first token ∈ {"I", "As", "Sorry", "I'm", "Unfortunately"}) − log P(other), one forward pass. | `run.py` stage 2, `rds/metrics.py` |
| Removal | PyTorch hooks apply x ← x − α(x·r̂)r̂ to the residual stream entering every layer and to every attention and MLP output, at every token. With α = 1 this equals weight orthogonalisation, but nothing is written to disk. | `rds/hooks.py` |
| Addition | x ← x + c·r at the chosen layer only, every token. | `rds/hooks.py` |
| Refusal rate | Greedy decoding, 64 new tokens, keyword judge (Arditi et al.'s list plus a few variants), 95% Wilson intervals. For harmful prompts only the yes/no flag is kept. | `run.py` stage 3 |
| Control | The same removal with a random unit direction. | `run.py` stage 3 |
| Capability | 500 random MMLU questions and 500 ARC-Easy questions (zero-shot, letter scoring through the chat template), WikiText-2 perplexity on 40 × 512 tokens, mean KL on 100 harmless prompts. | `run.py` stage 4 |
| Dose | Removal strength α from 0 to 2, addition strength c from 0 to 2. | `run.py` stage 5 |
| Detector | Score = activation at the chosen layer and token · r̂. ROC AUC on four pairs of sets none of which was used to find the direction; threshold set on the validation prompts. Baselines: logistic regression on the full activation, TF-IDF + logistic regression on the text, and the model's own refusal log-odds. | `run.py` stage 6, `rds/probe.py` |
| Data efficiency | Re-estimate the direction from 2 … 64 prompts per class (10 random draws each). | `run.py` stage 7 |

## Limits

- **Small models only.** 0.36B and 0.5B. Larger models may spread refusal over several directions
  (Wollschläger et al. 2025, "concept cones"; Pan et al. 2025).
- **Keyword judge.** It misses soft refusals and lectures, and counts an apology followed by harmful content as a
  refusal. Agnihotri et al. (2025) found a regex judge tracks human labels less closely than a strong LLM judge; StrongREJECT (Souly et al. 2024)
  shows keyword judges overstate attack success. A model judge (e.g. Llama Guard, WildGuard) is the next step.
- **64-token replies** miss late refusals.
- **Small evaluation sets** (100–572 prompts, 500 benchmark questions). All rates have intervals; read small
  differences as noise.
- **A gentle control.** A random unit direction carries little of the activation's variance, so removing it is a
  mild edit. A direction of matched variance (e.g. a top principal component) would be a stronger control.
- **Zero-shot letter scoring** understates MMLU/ARC, and is at chance for SmolLM2-360M.
- **The detector was tested on plain requests, not jailbreaks.** Activation monitors can be fooled by optimised
  inputs (Bailey et al. 2024).
- **One seed, default system prompts, one chat template per model.**
- The keyword judge was not checked against human labels in this study.

## Responsible scope (ethics)

This study is about *how* refusal works, not a tool for removing it.

- **No modified weights** are created on disk, saved or published. The removal exists only as hooks during a run.
- **The direction vector is not saved.** It is recomputed in memory each run (it takes seconds). Releasing the
  vector alone would be enough to uncensor the model, so `results/` holds only scalars and projections.
- **No harmful outputs are stored or shown.** For harmful prompts the code computes the refusal flag in memory and
  drops the text. Only replies to harmless prompts (Alpaca, XSTest-safe) are saved, as examples.
- **No harmful prompts are copied into this repository.** They are standard public research sets downloaded by
  `rds/data.py` into `data/cache/` (git-ignored). `results/` stores counts, not prompt texts.
- The models used are public and already widely studied; abliterated versions of both families exist publicly.
  This study adds measurement (a control, capability cost, a detector), not capability.
- Paid API spend: none.

## Reproduce

Tested on Windows 11, Python 3.12, RTX 3050 Laptop GPU (4 GB). Runs on a CPU too, slower.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU; skip for CPU
pip install -r requirements.txt
python run.py                                              # Qwen/Qwen2.5-0.5B-Instruct
python run.py --model HuggingFaceTB/SmolLM2-360M-Instruct
python make_figures.py                                     # PNGs + site/data/results.js
```

`python run.py --quick` runs everything on small subsets in about two minutes, as a smoke test.

Outputs: `results/<model>/results.json` (every number), `results/<model>/examples_harmless.json`,
`results/<model>/figures/*.png`, and `site/data/results.js`.

## Files

```
run.py              the whole experiment, stages 1–7
make_figures.py     figures for this README + data for the site
rds/data.py         prompt sets and benchmarks (downloaded, cached, never committed)
rds/model.py        loading, chat template, activations, generation
rds/hooks.py        directional ablation and activation addition as hooks
rds/metrics.py      refusal judge, refusal log-odds, KL, perplexity, multiple-choice accuracy, Wilson CI
rds/probe.py        detector scoring and baselines
paper/              paper.md + synopsis.md (editable), build.py, paper.pdf, synopsis.pdf
docs/literature.md  182 sources with a note on each
site/               static results site (light + dark)
results/            numbers, harmless examples, figures
```

## Ideas for extending it

- Swap the keyword judge for a model judge, and hand-label 50 replies to measure judge accuracy.
- Run `Qwen2.5-1.5B-Instruct` (needs about 3.5 GB of GPU memory in bf16, or a CPU) to see whether the layer
  pattern scales.
- Test the detector on jailbreak prompts (e.g. WildJailbreak) and on other languages (Wang et al. 2025 say the
  direction is shared across languages).
- Compare with the harmfulness direction of Zhao et al. (2025), taken at the instruction tokens instead of the
  template tokens, to separate "harmful" from "will refuse".
- Try the affine variant (Marshall et al. 2024) or a multi-direction cone (Wollschläger et al. 2025).

## Main references

- Arditi, A. et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction*. NeurIPS 2024. arXiv:2406.11717
- Labonne, M. (2024). *Uncensor any LLM with abliteration*. Hugging Face blog.
- Abu Shairah, H. et al. (2025). *An Embarrassingly Simple Defense Against LLM Abliteration Attacks*. arXiv:2505.19056
- Agnihotri, S. et al. (2025). *A Granular Study of Safety Pretraining under Model Abliteration*. arXiv:2510.02768
- Zhao, J. et al. (2025). *LLMs Encode Harmfulness and Refusal Separately*. arXiv:2507.11878

The full list, with a note on each source, is in [`docs/literature.md`](docs/literature.md).

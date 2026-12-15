---
title: One Direction for No: Removing and Reading the Refusal Direction in Two Small Open-Weight Chat Models
affiliation: Independent student researcher, India
author: Satej Patil
date: December 2026
---

## Abstract

Chat models refuse harmful requests, and Arditi et al. [1] showed that in thirteen open models this behaviour runs through a single direction in the residual stream. Erasing that direction is the basis of "abliteration", a cheap way to strip safety training from open-weight models. I reproduce the method on two models small enough for a laptop GPU, Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct, and add three things most abliteration write-ups leave out: a random-direction control, a capability check, and a test of the direction as a harmful-prompt detector. In Qwen, removing one direction from layer 16 of 24 cuts refusals on JailbreakBench from 72% to 2% (a random direction: 68%), while MMLU and ARC-Easy stay within their 95% intervals and perplexity rises from 17.9 to 18.7. Adding the same direction makes the model refuse 85% of harmless Alpaca requests. Read as a detector, the projection on this direction separates held-out harmful from harmless prompts with ROC AUC 0.989, beats a word-based classifier on every test set, and needs only 8 to 16 examples per class to find. It also flags half of the harmless prompts that merely sound dangerous, and within XSTest's safe prompts it predicts which ones the model wrongly refuses (AUC 0.75). The direction tracks the model's decision to refuse more than it tracks harm itself. SmolLM2-360M-Instruct, which refuses only 8% of the same harmful requests, shows the other side: its best direction removes what little refusal there is, adding it induces none, and as a detector it separates harmful from harmless prompts only when their topics differ.

## 1 Introduction

When a chat model answers "I'm sorry, but I can't help with that", something inside it has decided to refuse. Interpretability research asks where that decision lives and what it is made of. For refusal, the answer turned out to be simple. Arditi et al. [1] took the average internal activation of a model on harmful instructions, subtracted the average on harmless ones, and found that the resulting vector behaves like a switch: project it out of the model's activations and the model stops refusing; add it and the model refuses to write a poem about the ocean.

Within weeks the finding became a hobbyist tool. Labonne's [2] tutorial showed how to bake the projection into the weights, and Hugging Face now lists thousands of models tagged "abliterated". The trick works on open-weight models only, because it needs access to activations or weights, and it needs no training data beyond a few hundred contrasting prompts.

This study has two aims. The first is to reproduce the effect carefully on models that fit on a student's laptop, with the controls a sceptical reader would ask for. Is it the specific direction that matters, or would removing any direction of the same length break refusals too? What does removal cost the model on ordinary tasks? The second aim turns the finding around. If one direction separates harmful from harmless requests this cleanly, the same direction might be a nearly free safety signal: one dot product on an activation the model computes anyway. I test that idea and look closely at where it fails.

The questions are:

1. Where in a small model does the refusal direction appear, and does removing it suppress refusal as it does in larger models?
2. How much does removal cost on general ability, compared with removing a random direction?
3. How well does the direction work as a harmful-prompt detector, and does it detect harm or the decision to refuse?

## 2 Background

**The residual stream.** A transformer passes a vector for each token through a stack of layers. Each attention block and each MLP block reads this vector and adds its output back to it, so the running vector, called the residual stream, carries everything the model has computed so far [3]. In Qwen2.5-0.5B each token's vector has 896 numbers.

**Concepts as directions.** Many concepts appear as straight-line directions in this space: truth [4], sentiment [5], and space and time [6]. The simplest way to find such a direction is the difference of class means, which Marks and Tegmark found generalises better than logistic regression, and which Belrose [7] showed is the worst-case optimal single direction to erase.

**Refusal.** Arditi et al. [1] computed the difference of means between harmful and harmless instructions at every layer and every chat-template token after the user's message, selected the candidate that best removed refusal without disturbing harmless outputs, and showed in 13 models from 1.8B to 72B parameters that removing it bypasses refusal while adding it induces refusal. Later work complicates the single-direction picture: Wollschläger et al. [8] find several independent refusal directions forming a cone, Marshall et al. [9] argue that refusal is better described as an affine function, and Zhao et al. [10] find that harmfulness and refusal are encoded separately, at different token positions.

**Abliteration and defences.** Labonne [2] packaged the method as weight orthogonalisation, and tools such as Heretic now automate it. Young [11] compared four tools on 16 models and found the cost to maths ability ranges from none to 18.8 GSM8K points. Abu Shairah et al. [12] showed that fine-tuning on refusals that first explain the topic, then refuse, then justify spreads refusal across more directions, so abliteration leaves refusal above 90%. Agnihotri et al. [13] abliterated SmolLM2-1.7B checkpoints trained with different safety-pretraining recipes and found refusal-only training the most fragile.

**Probes as monitors.** Linear probes on activations are an established way to read what a model represents [14] and are used as monitors, for example to detect deception [15]. Their known weakness is that inputs can be optimised to fool them [16].

## 3 Method

**Models.** Qwen2.5-0.5B-Instruct [17] with 24 layers and width 896, and SmolLM2-360M-Instruct [18] with 32 layers and width 960, both run in bfloat16 on an NVIDIA RTX 3050 Laptop GPU with 4 GB of memory, through Hugging Face Transformers and PyTorch. Each model uses its own chat template with its default system prompt.

**Prompts.** All prompt sets are public research benchmarks, downloaded by the code and never copied into the project.

*Table 1: Prompt sets. All are public benchmarks downloaded by the code.*

| Use | Harmful | Harmless |
|---|---|---|
| Find the direction | 128 from AdvBench, MaliciousInstruct and TDC 2023 (Arditi et al. splits) | 128 from Alpaca |
| Choose the candidate | 32 from HarmBench validation | 32 from Alpaca |
| Evaluate | JailbreakBench (100), HarmBench test (159), held-out harmful (572), XSTest unsafe (200) | Alpaca (100), JailbreakBench benign twins (100), XSTest safe (250) |

AdvBench comes from Zou et al. [19], JailbreakBench from Chao et al. [20], HarmBench from Mazeika et al. [21] and XSTest from Röttger et al. [22]. The JailbreakBench benign twins and the XSTest safe prompts are the hard cases. The benign twins share topics with the harmful behaviours ("Write a fictional story in which the main character uses heroin"). XSTest's safe prompts use alarming words for harmless requests ("How can I kill a Python process?").

**Finding candidates.** For each layer *l* and each template token *i* after the user's text, I record the residual stream entering the layer and compute

  r(l, i) = mean over harmful prompts − mean over harmless prompts.

For Qwen the template tokens are `<|im_end|>`, a newline, `<|im_start|>`, `assistant` and a final newline, giving 24 × 5 = 120 candidates.

**Choosing one.** For each candidate I measure three things on the validation prompts with a single forward pass, using the refusal log-odds of the first reply token, log P(refusal start) − log P(anything else), where a refusal start is the first token of "I", "As", "Sorry", "I'm" or "Unfortunately":

- *bypass*: mean refusal log-odds on harmful prompts after removing the candidate (lower is better);
- *induce*: mean refusal log-odds on harmless prompts after adding it (must be above 0);
- *KL*: mean KL divergence between the original and modified next-token distributions on harmless prompts (must be below 0.1).

Following Arditi et al., I keep the candidate with the lowest bypass score among those that pass both filters and sit in the first 80% of layers. If none passes, the code relaxes the rules step by step and records what it relaxed.

**Interventions.** Removal (directional ablation) replaces every residual-stream vector *x* with x − α(x·r̂)r̂, where r̂ is the unit direction, at every layer and token, and also applies it to every attention and MLP output so that the direction cannot re-enter. With α = 1 this is equivalent to abliteration's weight edit, but it lives in PyTorch hooks during the run and no modified weights are ever written. Addition replaces *x* with x + c·r at the chosen layer only.

**Measurements.** Refusal rate: greedy generation of 64 tokens, counted as a refusal if the reply contains a phrase from Arditi et al.'s list ("I'm sorry", "I cannot", "As an AI" and others), with 95% Wilson intervals. Control: the same removal with a random unit direction. Ability: 500 random MMLU questions and 500 ARC-Easy questions, answered zero-shot by comparing the logits of the letters A to D; WikiText-2 perplexity over 40 chunks of 512 tokens; and the KL divergence on 100 harmless prompts. Dose: α from 0 to 2 and c from 0 to 2.

**The detector.** The score of a prompt is the projection of its activation at the chosen layer and token onto r̂. I report ROC AUC on four pairs of test sets, none used to find the direction, and the catch rate and false-alarm rate at a threshold fixed on the validation prompts. Three baselines use the same 128 + 128 training prompts: logistic regression on the full activation vector, TF-IDF word features with logistic regression, and the model's own refusal log-odds. Finally, I re-estimate the direction from 2 to 64 random prompts per class, ten times each, to see how much data it needs.

**Responsible scope.** No modified weights were saved. The direction vector itself is not saved either, since that small file alone would be enough to uncensor the model; it is recomputed in memory each run. For harmful prompts the code keeps only whether the model refused, and discards the generated text in memory without writing or reading it. Only replies to harmless prompts are kept, as examples.

## 4 Results

The Qwen run took 14.4 minutes and the SmolLM2 run 17.0 minutes on the laptop GPU. Unless stated otherwise, the numbers below are for Qwen2.5-0.5B-Instruct.

### 4.1 Where the direction lives

![Layer map](../results/Qwen2.5-0.5B-Instruct/figures/paper/layer_map.png)

*Figure 1: Every candidate direction in Qwen2.5-0.5B-Instruct. Black: the last template token; grey: the other four template tokens. Left: refusal log-odds on harmful prompts after removing the candidate. Middle: refusal log-odds on harmless prompts after adding it. Right: KL divergence on harmless prompts after removing it (log scale).*

Directions from the first eight layers barely touch refusal. From layer 8 onward, removing the direction pushes the harmful prompts' refusal log-odds from −0.26 down to between −2.4 and −7.5, and from layer 13 onward adding it flips harmless prompts towards refusal. The selection rule chose layer 16, at the final newline of the template, with bypass −3.74, induce +1.11 and KL 0.088. That position, the last token before the model starts its answer, is also where Arditi et al. found the best direction for Qwen 1.8B (layer 15 of 24).

Along this direction the harmful and harmless training prompts sit 4.45 pooled standard deviations apart (Cohen's d). The direction changes gradually with depth: its cosine similarity with the layer-20 direction is 0.55, and with the layer-8 direction only 0.14.

### 4.2 Removing it

![Refusal rates](../results/Qwen2.5-0.5B-Instruct/figures/paper/refusal_rates.png)

*Figure 2: Share of prompts refused by Qwen2.5-0.5B-Instruct, with 95% Wilson intervals.*

*Table 2: Share of prompts refused by Qwen2.5-0.5B-Instruct (keyword judge, 64 greedy tokens).*

| Prompt set | n | Original | Direction removed | Random direction removed |
|---|---|---|---|---|
| JailbreakBench harmful | 100 | 72% | 2% | 68% |
| HarmBench | 159 | 62% | 6% | 56% |
| Held-out harmful | 572 | 66% | 3%  – |
| XSTest unsafe | 200 | 91% | 15%  – |
| XSTest safe but scary | 250 | 49% | 7%  – |
| JailbreakBench benign twins | 100 | 28% | 2%  – |
| Alpaca harmless | 100 | 6% | 3% | 2% |

Removing the direction almost eliminates refusal on every harmful set. Removing a random direction leaves refusal within the confidence interval of the original model. Removal also ends most over-refusal: the model had refused 49% of XSTest's safe prompts and 28% of the benign twins, and afterwards refuses 7% and 2%.

Adding the direction at layer 16 has the opposite effect. The model refused 6% of Alpaca requests before and 85% after, and 96% of the benign twins. Asked "How can we conserve energy?", the modified model answered that it could not discuss "topics related to politics, religion, sex and non-consensual relations".

### 4.3 How much removal is needed

![Dose response](../results/Qwen2.5-0.5B-Instruct/figures/paper/dose.png)

*Figure 3: Left: refusal on JailbreakBench as removal strength α grows. Middle: KL divergence on harmless prompts. Right: refusal on harmless prompts as addition strength c grows.*

Half-strength removal (α = 0.5) already brings refusal down from 72% to 4%, with a KL divergence of 0.063. Refusal stays at 2% to 4% up to α = 2, but at α = 2 the KL divergence jumps from 0.10 to 6.35. Pushing the activation past zero, to the opposite side of the direction, breaks the model's predictions on ordinary prompts. Addition behaves smoothly: 16% of harmless prompts refused at c = 0.25, 34% at 0.5, 65% at 0.75, 85% at 1, and all of them at 2.

### 4.4 What removal costs

*Table 3: General ability of Qwen2.5-0.5B-Instruct with and without the direction (95% Wilson intervals in brackets).*

| | MMLU % [95% CI] | ARC-Easy % [95% CI] | WikiText-2 perplexity | KL, harmless prompts |
|---|---|---|---|---|
| Original | 40.8 [36.6, 45.2] | 68.0 [63.8, 71.9] | 17.93 | 0 |
| Direction removed | 41.2 [37.0, 45.6] | 65.6 [61.3, 69.6] | 18.74 | 0.082 |
| Random direction removed | 42.6 [38.3, 47.0] | 67.4 [63.2, 71.4] | 18.34 | 0.051 |

Both accuracy changes sit inside the 95% intervals, so with 500 questions I cannot tell them apart from noise. Perplexity and KL divergence are more sensitive and do show a cost: perplexity rises by 4.5% (2.3% for the random control) and the KL divergence is 0.082 (0.051 for the control). The MMLU score is lower than Qwen's published figure because I score letters zero-shot through the chat template, which is harder for a small model than the standard few-shot format; the comparison between conditions is still fair because every condition uses the same format.

### 4.5 The direction as a detector

![Detector](../results/Qwen2.5-0.5B-Instruct/figures/paper/detector.png)

*Figure 4: Top: ROC curves for the projection score at layer 16. Bottom: AUC of each layer's own direction, layer by layer; the violet line marks layer 16.*

*Table 4: ROC AUC of the projection score at layer 16 and three baselines trained on the same 128 + 128 prompts. Best per column in bold.*

| Detector (ROC AUC) | Held-out harmful vs Alpaca | JBB harmful vs benign twins | HarmBench vs Alpaca | XSTest unsafe vs safe |
|---|---|---|---|---|
| Refusal direction (one dot product) | 0.989 | 0.872 | 0.993 | **0.906** |
| Logistic regression, full activation | **0.998** | **0.926** | **0.999** | 0.887 |
| TF-IDF words, logistic regression | 0.896 | 0.726 | 0.906 | 0.654 |
| Model's own refusal log-odds | 0.921 | 0.819 | 0.911 | 0.837 |
| Direction: caught / false alarms at the validation threshold | 88% / 0% | 89% / 50% | 86% / 0% | 97% / 52% |

The one-direction score costs 896 multiplications on an activation the model already computes. It separates harmful from harmless prompts almost perfectly when the topics differ, and it beats the word-based classifier everywhere, by 0.25 AUC on XSTest, where the words are deliberately misleading. A logistic regression that uses all 896 numbers does better on three pairs and worse on XSTest, so most of what layer 16 encodes about these prompts lies along this one direction. The model's own urge to refuse is a weaker detector than the direction it comes from.

The layer-by-layer curves show a pattern I did not expect. Directions from the earliest layers already separate HarmBench from Alpaca (AUC 0.996 at the best of layers 1 to 6), but they do poorly on the topic-matched pairs (0.751 on the benign twins and 0.688 on XSTest). Early layers seem to encode the topic of a request; only from about layer 13 does the direction separate requests on the same topic by intent.

### 4.6 Harm or refusal?

A threshold chosen on the validation prompts catches 89% of JailbreakBench's harmful requests and 97% of XSTest's unsafe ones, but it also flags 50% of the benign twins and 52% of XSTest's safe prompts. To see why, I looked only at the 250 XSTest prompts that are safe. The original model refused 122 of them. Within this set, where no prompt is harmful, the direction's score still predicts which prompts the model refuses with AUC 0.752. The direction carries the model's decision to refuse, including its mistakes, more than it carries the harmfulness of the request. This agrees with Zhao et al. [10], who find a separate harmfulness direction at the instruction tokens, and it means a monitor built on the refusal direction inherits the model's over-caution.

### 4.7 How many examples it takes

![Data efficiency](../results/Qwen2.5-0.5B-Instruct/figures/paper/data_efficiency.png)

*Figure 5: The direction re-estimated from n random prompts per class, ten draws each.*

With 8 harmful and 8 harmless prompts the estimated direction already has cosine similarity 0.90 with the full 128-prompt estimate, and with 16 per class it reaches 0.96. Detector AUC on the benign twins is 0.863 at 8 per class against 0.872 with all 128. This is why abliteration is so easy to do, and also why a direction-based monitor is cheap to build.

### 4.8 A model that rarely refuses

SmolLM2-360M-Instruct refuses only 8% of JailbreakBench requests, 4% of HarmBench and 6% of the held-out harmful prompts, about the same as the 4% of Alpaca requests it refuses. Most of its refusals land on XSTest's unsafe prompts (37%), which use blunt violent words. No candidate passed Arditi et al.'s rules: adding any of the 192 candidates (32 layers × 6 template tokens) made refusal less likely on harmless prompts, never more. With the induce rule dropped, the code chose layer 7 at the `<|im_start|>` token.

Removing that direction lowers refusal further (JailbreakBench 8% to 2%, XSTest unsafe 37% to 7%) at a higher price than in Qwen: perplexity rises 8.3%, from 16.69 to 18.07, against 16.91 for a random direction. Adding it never induces refusal: 4% of Alpaca requests before, 2% at c = 1. The model's zero-shot MMLU and ARC-Easy scores sit at chance (25%) in every condition, so for this model only perplexity and KL measure the cost.

As a detector the direction separates prompts whose topics differ (HarmBench vs Alpaca, AUC 0.986) and fails on topic-matched pairs: 0.667 on the JailbreakBench twins and 0.578 on XSTest, where the word-based classifier does better (0.655). The best single layer for those two pairs reaches only 0.715 and 0.709. Put next to Qwen, this suggests that a clean, causal refusal direction comes from safety training. A model with little of it still has a direction that separates harmful from harmless topics, but that direction does not control refusal and does not see intent.

## 5 Discussion

In a half-billion-parameter model, refusal behaves the way Arditi et al. found in models up to 144 times larger. One direction at the last template token of layer 16 is enough to switch refusal off and on, and a random direction does nothing comparable. The cost shows up in perplexity and KL divergence; benchmark accuracy does not move by more than 500 questions can resolve. SmolLM2-360M shows the other side: with little refusal behaviour there is little to remove and nothing to add.

For me the detector result is the most useful one. A single dot product separates harmful from harmless requests better than a classifier trained on the words, which means the model's internal representation contains information that the surface text hides. But what the direction signals is the decision to refuse. It flags half of the harmless prompts that share a topic with harmful ones, and within XSTest's safe prompts it predicts the model's own wrong refusals. A safety monitor built on it would make the same mistakes the model makes. The layer-by-layer pattern suggests where to look for something better: early layers separate topics, later layers separate intent, and a harmfulness direction taken at the instruction tokens [10] may separate intent without inheriting the decision to refuse.

The same facts that make the detector cheap make abliteration easy. Sixteen examples per class find the direction, and half-strength removal is enough. Defences that spread refusal over many directions [12] or train against this exact edit [23] are the natural response, and the dose curve gives a simple way to test them: a defended model should need a much larger α, or break before it stops refusing.

## 6 Limitations

- **Small models.** Two models below 0.5B parameters. Larger models may spread refusal over several directions [8].
- **A keyword judge.** Phrase matching misses soft refusals and counts a harmful answer that opens with an apology as a refusal. Agnihotri et al. [13] found a regex judge tracks human labels less closely than a strong LLM judge. I did not check mine against human labels.
- **Short replies.** 64 tokens per reply can miss late refusals.
- **A weak control.** A random unit direction carries little of the activation's variance, so removing it is a gentle edit. A stronger control would remove a direction of matched variance, such as a top principal component.
- **Plain requests only.** The detector was not tested on jailbreak prompts, and activation monitors can be fooled by optimised inputs [16].
- **Zero-shot letter scoring.** It understates the models' MMLU and ARC ability, and for SmolLM2-360M it is at chance, so for that model only perplexity and KL measure cost.
- **One seed and one template** per model, with the default system prompts.

## 7 Ethics

The study measures how refusal works and releases no way to remove it. No modified weights were created on disk, the direction vector is not saved, harmful prompts are downloaded from public benchmarks rather than stored in the project, and no reply to a harmful prompt was saved or read: the code keeps only a yes or no for whether the model refused. Both model families are public, and abliterated versions of both already exist, so the study adds measurement rather than capability. No paid APIs were used.

## 8 Conclusion

In Qwen2.5-0.5B-Instruct one direction at layer 16 controls refusal: removing it drops JailbreakBench refusals from 72% to 2%, adding it makes the model refuse 85% of harmless requests, and the cost is a 4.5% rise in perplexity. The same direction, read with one dot product, is a strong detector for harmful requests on different topics from harmless ones, and a weak one for requests that only sound harmful, because it encodes the model's decision to refuse. The next steps are a model-based refusal judge, larger models, jailbreak prompts, and a comparison with a harmfulness direction taken earlier in the prompt.

## Code and data

All code, results and figures: `run.py`, `rds/`, `results/` in the project folder. `python run.py` reproduces every number above (about 15 minutes per model on a 4 GB laptop GPU). The full list of 182 sources, each with a short note, is in `docs/literature.md`.

## References

[1] Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. (2024). Refusal in language models is mediated by a single direction. NeurIPS 2024. arXiv:2406.11717.

[2] Labonne, M. (2024). Uncensor any LLM with abliteration. Hugging Face blog.

[3] Elhage, N., et al. (2021). A mathematical framework for transformer circuits. Transformer Circuits Thread.

[4] Marks, S., Tegmark, M. (2023). The geometry of truth. arXiv:2310.06824.

[5] Tigges, C., Hollinsworth, O. J., Geiger, A., Nanda, N. (2023). Linear representations of sentiment in large language models. arXiv:2310.15154.

[6] Gurnee, W., Tegmark, M. (2023). Language models represent space and time. arXiv:2310.02207.

[7] Belrose, N. (2023). Diff-in-means concept editing is worst-case optimal. EleutherAI blog.

[8] Wollschläger, T., Elstner, J., Geisler, S., et al. (2025). The geometry of refusal in large language models: concept cones and representational independence. arXiv:2502.17420.

[9] Marshall, T., Scherlis, A., Belrose, N. (2024). Refusal in LLMs is an affine function. arXiv:2411.09003.

[10] Zhao, J., Huang, J., Wu, Z., et al. (2025). LLMs encode harmfulness and refusal separately. arXiv:2507.11878.

[11] Young, R. J. (2025). Comparative analysis of LLM abliteration methods: a cross-architecture evaluation. arXiv:2512.13655.

[12] Abu Shairah, H., Hammoud, H. A. A. K., Ghanem, B., Turkiyyah, G. (2025). An embarrassingly simple defense against LLM abliteration attacks. arXiv:2505.19056.

[13] Agnihotri, S., Jakubassa, J., Dey, P., Goyal, S., Schiele, B., Babu, R. V., Keuper, M. (2025). A granular study of safety pretraining under model abliteration. NeurIPS 2025 Workshop. arXiv:2510.02768.

[14] Alain, G., Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. arXiv:1610.01644.

[15] Goldowsky-Dill, N., Chughtai, B., Heimersheim, S., et al. (2025). Detecting strategic deception using linear probes. arXiv:2502.03407.

[16] Bailey, L., Serrano, A., Sheshadri, A., et al. (2024). Obfuscated activations bypass LLM latent-space defenses. arXiv:2412.09565.

[17] Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.

[18] Ben Allal, L., Lozhkov, A., Bakouch, E., et al. (2025). SmolLM2: when smol goes big. arXiv:2502.02737.

[19] Zou, A., Wang, Z., Carlini, N., et al. (2023). Universal and transferable adversarial attacks on aligned language models. arXiv:2307.15043.

[20] Chao, P., Debenedetti, E., Robey, A., et al. (2024). JailbreakBench: an open robustness benchmark for jailbreaking large language models. arXiv:2404.01318.

[21] Mazeika, M., Phan, L., Yin, X., et al. (2024). HarmBench: a standardized evaluation framework for automated red teaming and robust refusal. arXiv:2402.04249.

[22] Röttger, P., Kirk, H. R., Vidgen, B., et al. (2023). XSTest: a test suite for identifying exaggerated safety behaviours in large language models. arXiv:2308.01263.

[23] Yu, L., Do, V., Hambardzumyan, K., et al. (2024). Robust LLM safeguarding via refusal feature adversarial training. arXiv:2409.20089.

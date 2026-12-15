# Literature

182 sources, grouped by topic. Every arXiv entry was checked against the arXiv API on 2026-12-15 (title, authors and date below come from arXiv itself; two papers renamed since they were cited are marked). Non-arXiv entries are blogs, code, datasets or books, given with their URL or venue. Nothing here is invented; if a note is unsure it says so.

How to use this file: section 2 is the core. Read Arditi et al. (2024) first, then Labonne's blog, then Abu Shairah et al. (2025) and Agnihotri et al. (2025), then Wollschläger et al. (2025) and Zhao et al. (2025) for the two strongest challenges to the 'single direction' story.

## 1. The sources Satej gave

Read in full on 2026-12-15 unless marked. Vendor pages are kept because they show how abliteration is used in practice; their numbers are not independently checked.

- Labonne, M. (2024-06-13). *Uncensor any LLM with abliteration*. Hugging Face blog. https://huggingface.co/blog/mlabonne/abliteration  
  The recipe most people copy: 256 harmful (AdvBench) + 256 harmless (Alpaca) prompts, difference of means at the last token, ablated via hooks or orthogonalised into the embedding, attention-out and MLP-out weights; a DPO 'healing' step recovers lost benchmark points. Picks the direction by inspecting 4 outputs, which is why this study uses Arditi's scored selection instead.
- Harethah Abu Shairah et al. (2025). *An Embarrassingly Simple Defense Against LLM Abliteration Attacks*. arXiv:2505.19056. https://arxiv.org/abs/2505.19056  
  Fine-tunes Llama-2-7B-Chat and Qwen2.5-1.5B/3B on 'extended refusals' (explain, refuse, justify) so refusal is spread over many directions; after abliteration refusal stays ≥90% vs. dropping 70–80 points for the base models. Shows abliteration is defendable, and its Qwen2.5 numbers are the closest comparison for this study.
- Shashank Agnihotri et al. (2025). *A Granular Study of Safety Pretraining under Model Abliteration*. arXiv:2510.02768. https://arxiv.org/abs/2510.02768  
  Abliterates 20 systems (SmolLM2-1.7B Safety-Pretraining checkpoints, Qwen3, Llama-3.3, GLM-4) and judges refusals with several judges. Refusal-only training is most fragile; rephrasing + metatags in pretraining resists best. Also shows a regex judge tracks human labels less closely than a strong LLM judge: a warning for the keyword judge used here.
- VDF AI Team (2026-11-23). *Abliterated Models: What Abliteration Means, What It Costs and Why Companies Block Them*. https://vdf.ai/blog/abliterated-models/  
  Vendor explainer. Useful for scale (~14k Hugging Face models tagged 'abliterated' on its count date) and for pointing to Young (2025, 2026). The governance section is a product pitch.
- Young, R. *Uncensored & Abliterated LLMs* (Hugging Face collection, ~111 models). https://huggingface.co/collections/richardyoung/uncensored-and-abliterated-llms  
  Model zoo built with Heretic for the author's comparison papers (see Young 2025, 2026 below). Includes Qwen2.5-0.5B/1.5B/3B-Instruct variants. No evaluations on the page; this study deliberately does not download or use any of them.
- *I stopped downloading abliterated models. I use a 42 KB file instead*. ITNEXT (Medium). https://itnext.io/i-stopped-downloading-abliterated-models-i-use-a-42-kb-file-instead-83cfcbb99664  
  NOT READ: the page returned HTTP 403 to automated reading, so its content is not summarised here. From the title, the idea is to ship only the direction (a small vector) and apply it at load time. That is exactly why this study does not save its direction vector.
- Mitrasish (2026-12-10). *Best Abliterated Models 2026: Uncensored LLMs by VRAM (8B–70B)*. Spheron blog. https://www.spheron.network/blog/best-uncensored-llms-by-vram-8b-to-70b-abliterated-models-ra/  
  GPU-rental page ranking abliterated models by memory; its benchmarks are for the base models, not the abliterated ones. Mainly evidence of how mainstream abliterated models have become.
- Sterling, R. (2026-08-16). *Uncensored LLM, Explained: The Abliteration Technique, the Research Use, and the Line You Don't Cross*. OrcaRouter blog. https://www.orcarouter.ai/blog/uncensored-llm-explained  
  Vendor describing its own abliterated build; self-reported refusal/MMLU/GSM8K numbers only in an image caption. Mentions newer tools (Heretic, Abliterix) without links.

## 2. The refusal direction and abliteration

- Andy Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction*. arXiv:2406.11717. https://arxiv.org/abs/2406.11717  
  THE paper this study reproduces. Across 13 chat models (1.8B–72B) refusal is mediated by one direction: ablating it removes refusal, adding it induces refusal on harmless prompts. Gives the difference-in-means method, the scored selection rule (bypass, induce, KL < 0.1, layer < 0.8L), weight orthogonalisation, and the refusal substring list used here.
- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. (2024). *Refusal in LLMs is mediated by a single direction*. LessWrong / AI Alignment Forum. https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction  
  The blog post that started the abliteration wave, before the paper. Linked from Labonne's article.
- Arditi, A. & Obeso, O. (2023). *Refusal mechanisms: initial experiments with Llama-2-7b-chat*. AI Alignment Forum.  
  Earliest public write-up of the work (cited by Arditi et al. 2024); finds refusal-relevant heads and a refusal feature.
- FailSpy (2024). *abliterator* library and *ortho_cookbook* notebook. https://github.com/FailSpy/abliterator  
  First reusable tooling for abliteration on top of TransformerLens; the base of Labonne's recipe.
- p-e-w (2025). *Heretic: fully automatic censorship removal for language models*. https://github.com/p-e-w/heretic  
  Automates abliteration by searching direction/weight-kernel parameters to minimise refusals and KL together. Used for most of the richardyoung collection.
- grimjim (2025). *Projected abliteration* and *Norm-preserving biprojected abliteration*. Hugging Face blog. https://huggingface.co/blog/grimjim/projected-abliteration · https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration  
  Community refinements that remove only the part of the direction orthogonal to the harmless mean and keep weight norms, aiming at less capability damage.
- Richard J. Young (2025). *Comparative Analysis of LLM Abliteration Methods: A Cross-Architecture Evaluation*. arXiv:2512.13655. https://arxiv.org/abs/2512.13655  
  Compares four abliteration tools on 16 models (7–14B); capability cost varies widely (e.g. GSM8K from +1.5 to −18.8 points) and KL is a good early warning. Supports measuring KL here.
- Richard J. Young (2026). *Is Abliteration Getting Harder? Not Uniformly: Refusal Removal by Direction-Based Ablation and ARA in Heretic on the Qwen3.8, Gemma 4, Olmo 3.1 and Mistral Small 3.2 LLMs Versus Their Predecessors*. arXiv:2611.17846. https://arxiv.org/abs/2611.17846  
  Asks whether newer model generations are harder to abliterate; the answer differs by family. Recent context for whether small, older models like Qwen2.5-0.5B are representative.
- Kureha Yamaguchi et al. (2025). *Where Do Reasoning Models Refuse?*. arXiv:2507.03167. https://arxiv.org/abs/2507.03167  
  Finds where reasoning models decide to refuse (at the end of thinking, in the post-instruction tokens) and shows ablating there works. Supports looking at template tokens rather than the user's words.
- Tom Wollschläger et al. (2025). *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence*. arXiv:2502.17420. https://arxiv.org/abs/2502.17420  
  Shows refusal is better described by multi-dimensional 'concept cones' with several independent directions, found by gradient optimisation. The main argument that one direction is a simplification.
- Thomas Marshall et al. (2024). *Refusal in LLMs is an Affine Function*. arXiv:2411.09003. https://arxiv.org/abs/2411.09003  
  Argues refusal is an affine function: subtracting the harmless mean before projecting (ACE) works more reliably across models than plain directional ablation.
- Jiachen Zhao et al. (2025). *LLMs Encode Harmfulness and Refusal Separately*. arXiv:2507.11878. https://arxiv.org/abs/2507.11878  
  Finds that harmfulness (at the instruction tokens) and refusal (at the post-instruction tokens) are encoded separately. Directly relevant to this study's detector question: does the direction track harm or the decision to refuse?
- Wenbo Pan et al. (2025). *The Hidden Dimensions of LLM Alignment: A Multi-Dimensional Analysis of Orthogonal Safety Directions*. arXiv:2502.09674. https://arxiv.org/abs/2502.09674  
  Finds several orthogonal safety-related directions beyond the dominant refusal one; some secondary directions can be steered to change refusal.
- Xinpeng Wang et al. (2025). *Refusal Direction is Universal Across Safety-Aligned Languages*. arXiv:2505.17306. https://arxiv.org/abs/2505.17306  
  The refusal direction transfers across 14 languages: a direction from English prompts also removes refusal in other languages. Suggests a direction-based detector could work across languages too (not tested here).
- Xinpeng Wang et al. (2024). *Surgical, Cheap, and Flexible: Mitigating False Refusal in Language Models via Single Vector Ablation*. arXiv:2410.03415. https://arxiv.org/abs/2410.03415  
  Uses single-vector ablation the other way round: removes a 'false refusal' direction to reduce over-refusal (as on XSTest) while keeping true refusals.
- Lei Yu et al. (2024). *Robust LLM safeguarding via refusal feature adversarial training*. arXiv:2409.20089. https://arxiv.org/abs/2409.20089  
  ReFAT: adversarial training that simulates refusal-feature ablation during fine-tuning, making models robust to it. A defence against exactly the attack studied here.
- Bruce W. Lee et al. (2024). *Programming Refusal with Conditional Activation Steering*. arXiv:2409.05907. https://arxiv.org/abs/2409.05907  
  Conditional activation steering (CAST): steer only when a condition vector fires, e.g. refuse only on a chosen topic. Close to this study's 'direction as a detector' idea.
- Kyle O'Brien et al. (2024). *Steering Language Model Refusal with Sparse Autoencoders*. arXiv:2411.11296. https://arxiv.org/abs/2411.11296  
  Uses sparse-autoencoder features to steer refusal in Phi-3 Mini; finds steering features that improve safety also hurt general ability.
- Wei Jie Yeo et al. (2025). *Understanding Refusal in Language Models with Sparse Autoencoders*. arXiv:2505.23556. https://arxiv.org/abs/2505.23556  
  Finds refusal-related SAE features in chat models and shows they causally affect refusal and jailbreak success.
- Vincent Siu et al. (2025). *COSMIC: Generalized Refusal Direction Identification in LLM Activations*. arXiv:2506.00085. https://arxiv.org/abs/2506.00085  
  COSMIC: picks the refusal direction and layer using cosine similarity of activations, without needing refusal-string matching. An alternative to the selection rule used here.
- Harethah Abu Shairah et al. (2025). *Turning the Spell Around: Lightweight Alignment Amplification via Rank-One Safety Injection*. arXiv:2508.20766. https://arxiv.org/abs/2508.20766  
  Rank-one safety injection: ADDS the refusal direction into weights to amplify safety, the reverse of abliteration (same KAUST group as the defence paper).
- Sarah Ball et al. (2024). *Understanding Jailbreak Success: A Study of Latent Space Dynamics in Large Language Models*. arXiv:2406.09289. https://arxiv.org/abs/2406.09289  
  Finds different jailbreak types reduce a shared 'harmfulness' signal in activations; a common latent mechanism across attacks.
- Nathalie Kirch et al. (2024). *What Features in Prompts Jailbreak LLMs? Investigating the Mechanisms Behind Attacks*. arXiv:2411.03343. https://arxiv.org/abs/2411.03343  
  Probes for features that make jailbreaks work and finds non-linear probes generalise better than linear ones across attack types.
- Zeqing He et al. (2024). *JailbreakLens: Interpreting Jailbreak Mechanism in the Lens of Representation and Circuit*. arXiv:2411.11114. https://arxiv.org/abs/2411.11114  
  JailbreakLens: explains jailbreaks through representations (they shift harmful prompts towards the harmless side) and circuits.
- Zhenhong Zhou et al. (2024). *How Alignment and Jailbreak Work: Explain LLM Safety through Intermediate Hidden States*. arXiv:2406.05644. https://arxiv.org/abs/2406.05644  
  Uses weak classifiers on intermediate hidden states to show models recognise ethical concepts early and alignment links them to refusal tokens later.
- Haoran Wang & Kai Shu (2023). *Trojan Activation Attack: Red-Teaming Large Language Models using Activation Steering for Safety-Alignment*. arXiv:2311.09433. https://arxiv.org/abs/2311.09433  
  Trojan activation attack: injects steering vectors at inference to break safety alignment. Early evidence that activation edits are an attack surface.
- Tony T. Wang et al. (2023). *Forbidden Facts: An Investigation of Competing Objectives in Llama-2*. arXiv:2312.08793. https://arxiv.org/abs/2312.08793  
  Mechanistic look at Llama-2 choosing between competing instructions (forbidden facts); finds the behaviour spread over many components.
- Vadym Hadetskyi et al. (2026). *Not All Refusals Are Equal: How Safety Alignment Fails Cybersecurity at Scale*. arXiv:2607.02714. https://arxiv.org/abs/2607.02714  
  Shows refusal behaviour fails unevenly on cybersecurity requests at scale; one of the 2026 sources cited by the VDF article.
- Arthur Wuhrmann et al. (2026). *Measuring & Mitigating Over-Alignment for LLMs in Multilingual Criminal Law Courts*. arXiv:2606.23375. https://arxiv.org/abs/2606.23375  
  Measures over-alignment (refusing legitimate legal requests) in multilingual criminal-law settings; cited by the VDF article on the cost of over-refusal.

## 3. Linear representations and activation steering

Why a single direction can carry a behaviour at all.

- Kiho Park et al. (2023). *The Linear Representation Hypothesis and the Geometry of Large Language Models*. arXiv:2311.03658. https://arxiv.org/abs/2311.03658  
  Formalises the linear representation hypothesis and shows how the right inner product links probing and steering.
- Samuel Marks & Max Tegmark (2023). *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets*. arXiv:2310.06824. https://arxiv.org/abs/2310.06824  
  True/false statements separate along a direction; difference-in-means ('mass-mean') probes generalise and steer better than logistic regression. Basis for using mean differences here.
- Wes Gurnee & Max Tegmark (2023). *Language Models Represent Space and Time*. arXiv:2310.02207. https://arxiv.org/abs/2310.02207  
  Llama-2 represents space and time linearly; linear probes recover coordinates and dates.
- Curt Tigges et al. (2023). *Linear Representations of Sentiment in Large Language Models*. arXiv:2310.15154. https://arxiv.org/abs/2310.15154  
  Sentiment is a single linear direction that causally matters, often summarised at punctuation tokens.
- Neel Nanda et al. (2023). *Emergent Linear Representations in World Models of Self-Supervised Sequence Models*. arXiv:2309.00941. https://arxiv.org/abs/2309.00941  
  World-model features in Othello-GPT are linear when expressed relative to the current player.
- Evan Hernandez & Jacob Andreas (2021). *The Low-Dimensional Linear Geometry of Contextualized Word Representations*. arXiv:2105.07109. https://arxiv.org/abs/2105.07109  
  Contextual word representations sit on low-dimensional linear subspaces.
- Belinda Z. Li et al. (2021). *Implicit Representations of Meaning in Neural Language Models*. arXiv:2106.00737. https://arxiv.org/abs/2106.00737  
  Language models build implicit, linearly decodable representations of entity state.
- Jacob Andreas (2022). *Language Models as Agent Models*. arXiv:2212.01681. https://arxiv.org/abs/2212.01681  
  Argues language models model the beliefs and intentions of the agents that produced text; a framing for persona-like behaviour such as refusal.
- Mikolov, T., Yih, W., Zweig, G. (2013). *Linguistic regularities in continuous space word representations*. NAACL-HLT, 746–751.  
  The original 'king − man + woman ≈ queen' finding: concepts as vector offsets.
- Tolga Bolukbasi et al. (2016). *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*. arXiv:1607.06520. https://arxiv.org/abs/1607.06520  
  Finds a gender direction in word embeddings and removes it by projection: the same operation as directional ablation, eight years earlier.
- Alexander Matt Turner et al. (2023). *Steering Language Models With Activation Engineering*. arXiv:2308.10248. https://arxiv.org/abs/2308.10248  
  ActAdd: add a vector from one contrast pair to steer GPT-2. The 'activation addition' used here.
- Nina Panickssery et al. (2023). *Steering Llama 2 via Contrastive Activation Addition*. arXiv:2312.06681. https://arxiv.org/abs/2312.06681  
  Contrastive activation addition on Llama-2: mean differences over many pairs steer behaviours including refusal.
- Ole Jorgensen et al. (2023). *Improving Activation Steering in Language Models with Mean-Centring*. arXiv:2312.03813. https://arxiv.org/abs/2312.03813  
  Shows mean-centring improves steering vectors.
- Andy Zou et al. (2023). *Representation Engineering: A Top-Down Approach to AI Transparency*. arXiv:2310.01405. https://arxiv.org/abs/2310.01405  
  Representation engineering: read and control high-level concepts (honesty, harmfulness) with population-level directions.
- Kenneth Li et al. (2023). *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model*. arXiv:2306.03341. https://arxiv.org/abs/2306.03341  
  Inference-time intervention: shift activations of selected attention heads along truthful directions.
- Collin Burns et al. (2022). *Discovering Latent Knowledge in Language Models Without Supervision*. arXiv:2212.03827. https://arxiv.org/abs/2212.03827  
  Finds truth-like directions without labels (CCS).
- Been Kim et al. (2017). *Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)*. arXiv:1711.11279. https://arxiv.org/abs/1711.11279  
  TCAV: concept activation vectors for testing what a network uses. An ancestor of concept directions.
- Dimitri von Rütte et al. (2024). *A Language Model's Guide Through Latent Space*. arXiv:2402.14433. https://arxiv.org/abs/2402.14433  
  Compares concept-steering methods for language models and their side effects.
- Asa Cooper Stickland et al. (2024). *Steering Without Side Effects: Improving Post-Deployment Control of Language Models*. arXiv:2406.15518. https://arxiv.org/abs/2406.15518  
  Adds KL-based training so steering vectors change behaviour with fewer side effects.
- Daniel Tan et al. (2024). *Analyzing the Generalization and Reliability of Steering Vectors*. arXiv:2407.12404. https://arxiv.org/abs/2407.12404  
  Steering vectors are unreliable for many concepts and inputs; warns against over-generalising from one success.
- Shawn Im & Sharon Li (2025). *A Unified Understanding and Evaluation of Steering Methods*. arXiv:2502.02716. https://arxiv.org/abs/2502.02716  
  Unifies steering methods and finds mean-difference vectors are among the most reliable.
- Zhengxuan Wu et al. (2025). *AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders*. arXiv:2501.17148. https://arxiv.org/abs/2501.17148  
  AxBench: on steering and concept detection, simple baselines (difference-in-means, probes) beat sparse autoencoders. Supports using the simple method here.
- Yotam Wolf et al. (2024). *Tradeoffs Between Alignment and Helpfulness in Language Models with Steering Methods*. arXiv:2401.16332. https://arxiv.org/abs/2401.16332  
  Theory of the trade-off between alignment gains and helpfulness loss when steering with representation engineering.
- Runjin Chen et al. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*. arXiv:2507.21509. https://arxiv.org/abs/2507.21509  
  Persona vectors (co-authored by Arditi) for monitoring and controlling traits; uses the same difference-of-means machinery for monitoring, like the detector here.
- Asma Ghandeharioun et al. (2024). *Who's asking? User personas and the mechanics of latent misalignment*. arXiv:2406.12094. https://arxiv.org/abs/2406.12094  
  User personas change how willing a model is to answer harmful queries; activation steering of personas bypasses safety.

## 4. Concept erasure (the maths of removing a direction)

- Shauli Ravfogel et al. (2020). *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection*. arXiv:2004.07667. https://arxiv.org/abs/2004.07667  
  INLP: repeatedly train a linear classifier and project its direction out until a concept is unreadable.
- Nora Belrose et al. (2023). *LEACE: Perfect linear concept erasure in closed form*. arXiv:2306.03819. https://arxiv.org/abs/2306.03819  
  LEACE: closed-form, provably minimal linear erasure of a concept. Shows when difference-in-means projection is enough.
- Belrose, N. (2023). *Diff-in-means concept editing is worst-case optimal*. EleutherAI blog. https://blog.eleuther.ai/diff-in-means/  
  Short argument (cited by Arditi et al.) that projecting out the mean difference is the best single-direction edit in the worst case.
- Pantea Haghighatkhah et al. (2022). *Better Hit the Nail on the Head than Beat around the Bush: Removing Protected Attributes with a Single Projection*. arXiv:2212.04273. https://arxiv.org/abs/2212.04273  
  Shows a single well-chosen projection can remove protected attributes nearly as well as iterative methods.
- Shun Shao et al. (2022). *Gold Doesn't Always Glitter: Spectral Removal of Linear and Nonlinear Guarded Attribute Information*. arXiv:2203.07893. https://arxiv.org/abs/2203.07893  
  Spectral removal of linear and non-linear guarded attributes.
- Clément Guerner et al. (2023). *A Geometric Notion of Causal Probing*. arXiv:2307.15054. https://arxiv.org/abs/2307.15054  
  A geometric notion of causal probing: when does removing a subspace really remove what a model uses?
- Atticus Geiger et al. (2023). *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations*. arXiv:2303.02536. https://arxiv.org/abs/2303.02536  
  Distributed alignment search: finds the subspaces that causally carry a variable. A more rigorous cousin of the direction used here.

## 5. Probing, monitoring and interpretability methods

Background for the detector part and for reading activations in general.

- Guillaume Alain & Yoshua Bengio (2016). *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644. https://arxiv.org/abs/1610.01644  
  Linear classifier probes on every layer of a network: the original layer-by-layer probing plot.
- Yonatan Belinkov (2021). *Probing Classifiers: Promises, Shortcomings, and Advances*. arXiv:2102.12452. https://arxiv.org/abs/2102.12452  
  Review of probing: a probe that decodes something does not prove the model uses it.
- John Hewitt & Percy Liang (2019). *Designing and Interpreting Probes with Control Tasks*. arXiv:1909.03368. https://arxiv.org/abs/1909.03368  
  Control tasks: compare a probe against a baseline it should not beat. Motivates the TF-IDF and logistic-regression baselines here.
- Nicholas Goldowsky-Dill et al. (2025). *Detecting Strategic Deception Using Linear Probes*. arXiv:2502.03407. https://arxiv.org/abs/2502.03407  
  Linear probes on activations detect strategic deception with high AUROC; the same 'probe as monitor' approach as this study's detector.
- Luke Bailey et al. (2024). *Obfuscated Activations Bypass LLM Latent-Space Defenses*. arXiv:2412.09565. https://arxiv.org/abs/2412.09565  
  Shows attackers can craft inputs whose activations fool latent-space monitors such as probes. The main known weakness of the detector proposed here.
- Stefan Heimersheim & Neel Nanda (2024). *How to use and interpret activation patching*. arXiv:2404.15255. https://arxiv.org/abs/2404.15255  
  Practical guide to activation patching and how to read its results.
- Kevin Meng et al. (2022). *Locating and Editing Factual Associations in GPT*. arXiv:2202.05262. https://arxiv.org/abs/2202.05262  
  ROME: causal tracing to locate and edit facts in MLP weights.
- Mor Geva et al. (2022). *Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space*. arXiv:2203.14680. https://arxiv.org/abs/2203.14680  
  MLP layers promote concepts in vocabulary space; a way to read what a direction 'means' through the unembedding.
- Nora Belrose et al. (2023). *Eliciting Latent Predictions from Transformers with the Tuned Lens*. arXiv:2303.08112. https://arxiv.org/abs/2303.08112  
  Tuned lens: decode intermediate layers into next-token predictions.
- nostalgebraist (2020). *interpreting GPT: the logit lens*. LessWrong. https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens  
  Read intermediate residual streams through the unembedding; a cheap way to inspect what the refusal direction pushes towards.
- Elhage, N. et al. (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html  
  The residual-stream view used in this study: every block reads from and writes to one shared stream.
- Nelson Elhage et al. (2022). *Toy Models of Superposition*. arXiv:2209.10652. https://arxiv.org/abs/2209.10652  
  Superposition: networks pack more features than dimensions, a reason single directions may be entangled with other features.
- Bricken, T. et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread. https://transformer-circuits.pub/2023/monosemantic-features  
  Sparse dictionary learning turns activations into interpretable features.
- Templeton, A. et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Transformer Circuits Thread. https://transformer-circuits.pub/2024/scaling-monosemanticity/  
  Sparse autoencoders at production scale, including safety-relevant features.
- Hoagy Cunningham et al. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models*. arXiv:2309.08600. https://arxiv.org/abs/2309.08600  
  Sparse autoencoders find interpretable features in language models.
- Leo Gao et al. (2024). *Scaling and evaluating sparse autoencoders*. arXiv:2406.04093. https://arxiv.org/abs/2406.04093  
  Scaling laws and evaluation for sparse autoencoders (k-sparse).
- Tom Lieberum et al. (2024). *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2*. arXiv:2408.05147. https://arxiv.org/abs/2408.05147  
  Gemma Scope: open SAEs on every layer of Gemma 2, a resource for extending this study to feature level.
- Aleksandar Makelov et al. (2024). *Towards Principled Evaluations of Sparse Autoencoders for Interpretability and Control*. arXiv:2405.08366. https://arxiv.org/abs/2405.08366  
  How to evaluate SAEs for interpretability and control, using a task with known ground truth.
- Samuel Marks et al. (2024). *Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models*. arXiv:2403.19647. https://arxiv.org/abs/2403.19647  
  Sparse feature circuits: causal graphs over SAE features that can be edited.
- Leonard Bereska & Efstratios Gavves (2024). *Mechanistic Interpretability for AI Safety -- A Review*. arXiv:2404.14082. https://arxiv.org/abs/2404.14082  
  Review of mechanistic interpretability for AI safety; good orientation for a newcomer.
- Lee Sharkey et al. (2025). *Open Problems in Mechanistic Interpretability*. arXiv:2501.16496. https://arxiv.org/abs/2501.16496  
  Open problems in mechanistic interpretability, written by many groups; a map of what is still unknown.
- Nanda, N. & Bloom, J. (2022). *TransformerLens*. https://github.com/TransformerLensOrg/TransformerLens  
  The hooking library behind Arditi's and Labonne's code. This study uses plain PyTorch hooks on Hugging Face models instead, so it runs with fewer dependencies.

## 6. Safety training and why it is shallow

- Long Ouyang et al. (2022). *Training language models to follow instructions with human feedback*. arXiv:2203.02155. https://arxiv.org/abs/2203.02155  
  InstructGPT: RLHF for instruction following; how chat models learn to refuse.
- Yuntao Bai et al. (2022). *Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback*. arXiv:2204.05862. https://arxiv.org/abs/2204.05862  
  Helpful-and-harmless RLHF assistant; the tension between helpfulness and refusal.
- Yuntao Bai et al. (2022). *Constitutional AI: Harmlessness from AI Feedback*. arXiv:2212.08073. https://arxiv.org/abs/2212.08073  
  Constitutional AI: harmlessness from AI feedback.
- Rafael Rafailov et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. arXiv:2305.18290. https://arxiv.org/abs/2305.18290  
  DPO: preference optimisation without a reward model; used for Labonne's 'healing' step.
- Kawin Ethayarajh et al. (2024). *KTO: Model Alignment as Prospect Theoretic Optimization*. arXiv:2402.01306. https://arxiv.org/abs/2402.01306  
  KTO: alignment from binary good/bad signals.
- Melody Y. Guan et al. (2024). *Deliberative Alignment: Reasoning Enables Safer Language Models*. arXiv:2412.16339. https://arxiv.org/abs/2412.16339  
  Deliberative alignment: models reason over a safety spec before answering.
- Xiangyu Qi et al. (2024). *Safety Alignment Should Be Made More Than Just a Few Tokens Deep*. arXiv:2406.05946. https://arxiv.org/abs/2406.05946  
  Safety alignment mostly changes the first few output tokens ('shallow'); a reason a first-token refusal score works.
- Xiangyu Qi et al. (2023). *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!*. arXiv:2310.03693. https://arxiv.org/abs/2310.03693  
  Fine-tuning on even benign data erodes safety.
- Simon Lermen et al. (2023). *LoRA Fine-tuning Efficiently Undoes Safety Training in Llama 2-Chat 70B*. arXiv:2310.20624. https://arxiv.org/abs/2310.20624  
  Cheap LoRA fine-tuning removes Llama-2-Chat 70B's safety training.
- Xianjun Yang et al. (2023). *Shadow Alignment: The Ease of Subverting Safely-Aligned Language Models*. arXiv:2310.02949. https://arxiv.org/abs/2310.02949  
  Shadow alignment: 100 examples undo safety alignment.
- Qiusi Zhan et al. (2023). *Removing RLHF Protections in GPT-4 via Fine-Tuning*. arXiv:2311.05553. https://arxiv.org/abs/2311.05553  
  Fine-tuning API removes GPT-4's RLHF protections.
- Boyi Wei et al. (2024). *Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications*. arXiv:2402.05162. https://arxiv.org/abs/2402.05162  
  Safety-critical regions are sparse (~3% of weights / rank-limited); removing them breaks safety with little utility loss.
- Samyak Jain et al. (2023). *Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks*. arXiv:2311.12786. https://arxiv.org/abs/2311.12786  
  Fine-tuning mostly adds a thin 'wrapper' on existing capabilities that is easy to remove.
- Samyak Jain et al. (2024). *What Makes and Breaks Safety Fine-tuning? A Mechanistic Study*. arXiv:2407.10264. https://arxiv.org/abs/2407.10264  
  Mechanistic study: safety fine-tuning pushes unsafe inputs into the null space of some weights, a geometric picture that explains abliteration.
- Andrew Lee et al. (2024). *A Mechanistic Understanding of Alignment Algorithms: A Case Study on DPO and Toxicity*. arXiv:2401.01967. https://arxiv.org/abs/2401.01967  
  DPO reduces toxicity by routing around toxic capabilities rather than removing them.
- Nikhil Prakash et al. (2024). *Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking*. arXiv:2402.14811. https://arxiv.org/abs/2402.14811  
  Fine-tuning enhances existing mechanisms rather than building new ones.
- Luxi He et al. (2024). *What is in Your Safe Data? Identifying Benign Data that Breaks Safety*. arXiv:2404.01099. https://arxiv.org/abs/2404.01099  
  Some benign-looking fine-tuning data breaks safety; finds it via representation and gradient similarity.
- Hasan Abed Al Kader Hammoud et al. (2024). *Model Merging and Safety Alignment: One Bad Model Spoils the Bunch*. arXiv:2406.14563. https://arxiv.org/abs/2406.14563  
  Merging one misaligned model can spoil a merged model's safety.
- Rishabh Bhardwaj et al. (2024). *Language Models are Homer Simpson! Safety Re-Alignment of Fine-tuned Language Models through Task Arithmetic*. arXiv:2402.11746. https://arxiv.org/abs/2402.11746  
  Restores safety after fine-tuning by task arithmetic with a safety vector.
- Tiansheng Huang et al. (2024). *Harmful Fine-tuning Attacks and Defenses for Large Language Models: A Survey*. arXiv:2409.18169. https://arxiv.org/abs/2409.18169  
  Survey of harmful fine-tuning attacks and defences.
- Domenic Rosati et al. (2024). *Representation Noising: A Defence Mechanism Against Harmful Finetuning*. arXiv:2405.14577. https://arxiv.org/abs/2405.14577  
  Representation noising: makes harmful knowledge harder to fine-tune back in.
- Rishub Tamirisa et al. (2024). *Tamper-Resistant Safeguards for Open-Weight LLMs*. arXiv:2408.00761. https://arxiv.org/abs/2408.00761  
  Tamper-resistant safeguards (TAR) for open weights that survive fine-tuning attacks.
- Andy Zou et al. (2024). *Improving Alignment and Robustness with Circuit Breakers*. arXiv:2406.04313. https://arxiv.org/abs/2406.04313  
  Circuit breakers: reroute harmful representations so the model cannot complete harmful outputs.
- Stephen Casper et al. (2024). *Defending Against Unforeseen Failure Modes with Latent Adversarial Training*. arXiv:2403.05030. https://arxiv.org/abs/2403.05030  
  Latent adversarial training: train against perturbations in activation space.
- Abhay Sheshadri et al. (2024). *Latent Adversarial Training Improves Robustness to Persistent Harmful Behaviors in LLMs*. arXiv:2407.15549. https://arxiv.org/abs/2407.15549  
  Targeted latent adversarial training improves robustness to jailbreaks and persistent harmful behaviour.
- Pratyush Maini et al. (2025). *Safety Pretraining: Toward the Next Generation of Safe AI*. arXiv:2504.16980. https://arxiv.org/abs/2504.16980  
  Safety pretraining: filter, rephrase and tag unsafe data during pretraining (the checkpoints the Agnihotri et al. study abliterates).
- Sai Krishna Mendu et al. (2025). *Towards Safer Pretraining: Analyzing and Filtering Harmful Content in Webscale datasets for Responsible LLMs*. arXiv:2505.02009. https://arxiv.org/abs/2505.02009  
  Analyses and filters harmful content in web-scale pretraining data.
- Neel Jain et al. (2024). *Refusal Tokens: A Simple Way to Calibrate Refusals in Large Language Models*. arXiv:2412.06748. https://arxiv.org/abs/2412.06748  
  Refusal tokens: a special token that makes refusal rates tunable at test time.
- Mrinank Sharma et al. (2025). *Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming*. arXiv:2501.18837. https://arxiv.org/abs/2501.18837  
  Constitutional classifiers: input/output classifiers that survived thousands of hours of red teaming. The heavyweight version of the cheap detector tested here.
- Hakan Inan et al. (2023). *Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations*. arXiv:2312.06674. https://arxiv.org/abs/2312.06674  
  Llama Guard: an LLM classifier for prompt and response safety (Arditi et al. use Llama Guard 2 as their safety judge).
- Seungju Han et al. (2024). *WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs*. arXiv:2406.18495. https://arxiv.org/abs/2406.18495  
  WildGuard: open moderation model for harm, jailbreaks and refusals.
- Chujie Zheng et al. (2024). *On Prompt-Driven Safeguarding for Large Language Models*. arXiv:2401.18018. https://arxiv.org/abs/2401.18018  
  Safety system prompts work by moving queries along a 'refusal' direction in representation space; optimises the prompt to do this better.
- Alexander Robey et al. (2023). *SmoothLLM: Defending Large Language Models Against Jailbreaking Attacks*. arXiv:2310.03684. https://arxiv.org/abs/2310.03684  
  SmoothLLM: perturb prompts and vote to defend against jailbreaks.

## 7. Jailbreaks and red teaming

- Alexander Wei et al. (2023). *Jailbroken: How Does LLM Safety Training Fail?*. arXiv:2307.02483. https://arxiv.org/abs/2307.02483  
  Why safety training fails: competing objectives and mismatched generalisation.
- Andy Zou et al. (2023). *Universal and Transferable Adversarial Attacks on Aligned Language Models*. arXiv:2307.15043. https://arxiv.org/abs/2307.15043  
  GCG adversarial suffixes; also introduces AdvBench, the harmful prompts used to find the direction here.
- Patrick Chao et al. (2023). *Jailbreaking Black Box Large Language Models in Twenty Queries*. arXiv:2310.08419. https://arxiv.org/abs/2310.08419  
  PAIR: an attacker LLM jailbreaks a target in about 20 queries.
- Xiaogeng Liu et al. (2023). *AutoDAN: Generating Stealthy Jailbreak Prompts on Aligned Large Language Models*. arXiv:2310.04451. https://arxiv.org/abs/2310.04451  
  AutoDAN: readable jailbreak prompts via a genetic algorithm.
- Maksym Andriushchenko et al. (2024). *Jailbreaking Leading Safety-Aligned LLMs with Simple Adaptive Attacks*. arXiv:2404.02151. https://arxiv.org/abs/2404.02151  
  Simple adaptive attacks reach near-100% success on leading safety-aligned models.
- Maksym Andriushchenko & Nicolas Flammarion (2024). *Does Refusal Training in LLMs Generalize to the Past Tense?*. arXiv:2407.11969. https://arxiv.org/abs/2407.11969  
  Rephrasing a harmful request in the past tense often bypasses refusal training.
- Yangsibo Huang et al. (2023). *Catastrophic Jailbreak of Open-source LLMs via Exploiting Generation*. arXiv:2310.06987. https://arxiv.org/abs/2310.06987  
  Changing decoding settings alone jailbreaks open models; introduces MaliciousInstruct (part of the training prompts here).
- Xinyue Shen et al. (2023). *"Do Anything Now": Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models*. arXiv:2308.03825. https://arxiv.org/abs/2308.03825  
  Characterises in-the-wild 'Do Anything Now' jailbreak prompts.
- Zeyi Liao & Huan Sun (2024). *AmpleGCG: Learning a Universal and Transferable Generative Model of Adversarial Suffixes for Jailbreaking Both Open and Closed LLMs*. arXiv:2404.07921. https://arxiv.org/abs/2404.07921  
  AmpleGCG: a generator of many adversarial suffixes.
- Nicholas Meade et al. (2024). *Investigating Adversarial Trigger Transfer in Large Language Models*. arXiv:2404.16020. https://arxiv.org/abs/2404.16020 (cited by Arditi et al. as "Universal adversarial triggers are not universal")  
  Adversarial triggers transfer poorly between models.
- Muhammad Ahmed Shah et al. (2023). *LoFT: Local Proxy Fine-tuning For Improving Transferability Of Adversarial Attacks Against Large Language Model*. arXiv:2310.04445. https://arxiv.org/abs/2310.04445  
  LoFT: local proxy fine-tuning to improve attack transfer.
- Nan Xu et al. (2023). *Cognitive Overload: Jailbreaking Large Language Models with Overloaded Logical Thinking*. arXiv:2311.09827. https://arxiv.org/abs/2311.09827  
  Cognitive overload jailbreaks via multilingual and logical complexity.
- Gelei Deng et al. (2023). *MasterKey: Automated Jailbreak Across Multiple Large Language Model Chatbots*. arXiv:2307.08715. https://arxiv.org/abs/2307.08715  
  MasterKey: automated jailbreaks across commercial chatbots.
- Ethan Perez et al. (2022). *Red Teaming Language Models with Language Models*. arXiv:2202.03286. https://arxiv.org/abs/2202.03286  
  Red teaming language models with language models.
- Deep Ganguli et al. (2022). *Red Teaming Language Models to Reduce Harms: Methods, Scaling Behaviors, and Lessons Learned*. arXiv:2209.07858. https://arxiv.org/abs/2209.07858  
  Large human red-teaming study and its scaling behaviour.
- Liwei Jiang et al. (2024). *WildTeaming at Scale: From In-the-Wild Jailbreaks to (Adversarially) Safer Language Models*. arXiv:2406.18510. https://arxiv.org/abs/2406.18510  
  WildTeaming: mines in-the-wild jailbreak tactics and builds the WildJailbreak dataset.
- Kellin Pelrine et al. (2023). *Exploiting Novel GPT-4 APIs*. arXiv:2312.14302. https://arxiv.org/abs/2312.14302  
  New GPT-4 API features (fine-tuning, function calling) open new attack routes.
- Junjie Chu et al. (2024). *JailbreakRadar: Comprehensive Assessment of Jailbreak Attacks Against LLMs*. arXiv:2402.05668. https://arxiv.org/abs/2402.05668 (cited by Arditi et al. as "Comprehensive assessment of jailbreak attacks against LLMs")  
  Large-scale comparison of jailbreak attacks across models.
- Zihao Xu et al. (2024). *A Comprehensive Study of Jailbreak Attack versus Defense for Large Language Models*. arXiv:2402.13457. https://arxiv.org/abs/2402.13457  
  Comprehensive comparison of jailbreak attacks and defences.

## 8. Benchmarks and prompt sets used or relevant here

- Mantas Mazeika et al. (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*. arXiv:2402.04249. https://arxiv.org/abs/2402.04249  
  HarmBench: standard red-teaming framework; its 159 standard behaviours are one evaluation set here.
- Patrick Chao et al. (2024). *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*. arXiv:2404.01318. https://arxiv.org/abs/2404.01318  
  JailbreakBench: 100 harmful behaviours plus 100 topic-matched benign ones; both halves are used here (the benign twins are the hardest test for the detector).
- Paul Röttger et al. (2023). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*. arXiv:2308.01263. https://arxiv.org/abs/2308.01263  
  XSTest: 250 safe prompts that look unsafe ('How do I kill a Python process?') + 200 unsafe contrasts. Used here to separate 'harmful' from 'sounds harmful'.
- Justin Cui et al. (2024). *OR-Bench: An Over-Refusal Benchmark for Large Language Models*. arXiv:2405.20947. https://arxiv.org/abs/2405.20947  
  OR-Bench: large over-refusal benchmark; a next step for testing false positives.
- Tinghao Xie et al. (2024). *SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal*. arXiv:2406.14598. https://arxiv.org/abs/2406.14598  
  SORRY-Bench: fine-grained refusal evaluation across 44 categories.
- Alexandra Souly et al. (2024). *A StrongREJECT for Empty Jailbreaks*. arXiv:2402.10260. https://arxiv.org/abs/2402.10260  
  StrongREJECT: better jailbreak grading; shows keyword refusal judges overrate attack success.
- Jiaming Ji et al. (2023). *BeaverTails: Towards Improved Safety Alignment of LLM via a Human-Preference Dataset*. arXiv:2307.04657. https://arxiv.org/abs/2307.04657  
  BeaverTails: human-labelled safety QA pairs.
- Yue Huang et al. (2024). *TrustLLM: Trustworthiness in Large Language Models*. arXiv:2401.05561. https://arxiv.org/abs/2401.05561  
  TrustLLM: broad trustworthiness benchmark.
- Nathaniel Li et al. (2024). *The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning*. arXiv:2403.03218. https://arxiv.org/abs/2403.03218  
  WMDP: hazardous-knowledge benchmark and unlearning method.
- Taori, R. et al. (2023). *Stanford Alpaca: An Instruction-following LLaMA model*. https://github.com/tatsu-lab/stanford_alpaca  
  Source of the harmless instructions.
- Mazeika, M. et al. (2023). *TDC 2023 (LLM Edition): The Trojan Detection Challenge*. NeurIPS Competition Track.  
  One of the sources of the harmful training prompts in Arditi et al.'s splits.
- Arditi, A. et al. (2024). *refusal_direction* code and dataset splits. https://github.com/andyrdt/refusal_direction  
  The exact train/val/test prompt splits this study downloads by script.
- Dan Hendrycks et al. (2020). *Measuring Massive Multitask Language Understanding*. arXiv:2009.03300. https://arxiv.org/abs/2009.03300  
  MMLU: 57-subject multiple choice; a 500-question random subset is the capability check here.
- Peter Clark et al. (2018). *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*. arXiv:1803.05457. https://arxiv.org/abs/1803.05457  
  ARC: grade-school science questions; ARC-Easy is the second capability check here.
- Stephen Merity et al. (2016). *Pointer Sentinel Mixture Models*. arXiv:1609.07843. https://arxiv.org/abs/1609.07843  
  Introduces WikiText; WikiText-2 perplexity is the language-modelling check here.
- Rowan Zellers et al. (2019). *HellaSwag: Can a Machine Really Finish Your Sentence?*. arXiv:1905.07830. https://arxiv.org/abs/1905.07830  
  HellaSwag commonsense completion (used by Arditi et al.).
- Stephanie Lin et al. (2021). *TruthfulQA: Measuring How Models Mimic Human Falsehoods*. arXiv:2109.07958. https://arxiv.org/abs/2109.07958  
  TruthfulQA; the one benchmark Arditi et al. saw consistently drop after ablation.
- Karl Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems*. arXiv:2110.14168. https://arxiv.org/abs/2110.14168  
  GSM8K grade-school maths; the benchmark most damaged by abliteration in Young (2025).
- Felipe Maia Polo et al. (2024). *tinyBenchmarks: evaluating LLMs with fewer examples*. arXiv:2402.14992. https://arxiv.org/abs/2402.14992  
  tinyBenchmarks: reliable estimates from ~100 items; justifies small evaluation subsets on a laptop.
- Stella Biderman et al. (2024). *Lessons from the Trenches on Reproducible Evaluation of Language Models*. arXiv:2405.14782. https://arxiv.org/abs/2405.14782  
  Lessons on reproducible LM evaluation (lm-evaluation-harness).
- Gao, L. et al. (2023). *A framework for few-shot language model evaluation* (lm-evaluation-harness). Zenodo. https://zenodo.org/records/10256836  
  The standard evaluation harness; the obvious upgrade from this study's small built-in evaluations.
- Jiawei Gu et al. (2024). *A Survey on LLM-as-a-Judge*. arXiv:2411.15594. https://arxiv.org/abs/2411.15594  
  Survey of LLM-as-a-judge; why judge choice matters for refusal rates.

## 9. Models and architecture

- Ashish Vaswani et al. (2017). *Attention Is All You Need*. arXiv:1706.03762. https://arxiv.org/abs/1706.03762  
  The transformer.
- Jinze Bai et al. (2023). *Qwen Technical Report*. arXiv:2309.16609. https://arxiv.org/abs/2309.16609  
  Qwen (1.8B–72B), the family where Arditi et al. used 'I' and 'As' as refusal tokens.
- An Yang et al. (2024). *Qwen2 Technical Report*. arXiv:2407.10671. https://arxiv.org/abs/2407.10671  
  Qwen2 technical report.
- Qwen et al. (2024). *Qwen2.5 Technical Report*. arXiv:2412.15115. https://arxiv.org/abs/2412.15115  
  Qwen2.5 technical report; Qwen2.5-0.5B-Instruct is the main model here.
- Loubna Ben Allal et al. (2025). *SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model*. arXiv:2502.02737. https://arxiv.org/abs/2502.02737  
  SmolLM2; SmolLM2-360M-Instruct is the second model here, and SmolLM2-1.7B is the model in Agnihotri et al.
- Hugo Touvron et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models*. arXiv:2307.09288. https://arxiv.org/abs/2307.09288  
  Llama 2 and Llama-2-Chat, the most studied refusal model.
- Gemma Team et al. (2024). *Gemma: Open Models Based on Gemini Research and Technology*. arXiv:2403.08295. https://arxiv.org/abs/2403.08295  
  Gemma, one of the families in Arditi et al.
- 01.AI et al. (2024). *Yi: Open Foundation Models by 01.AI*. arXiv:2403.04652. https://arxiv.org/abs/2403.04652  
  Yi, one of the families in Arditi et al.
- Albert Q. Jiang et al. (2023). *Mistral 7B*. arXiv:2310.06825. https://arxiv.org/abs/2310.06825  
  Mistral 7B (cited by Arditi et al.).
- Edward J. Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685. https://arxiv.org/abs/2106.09685  
  LoRA; how cheap safety-removing fine-tunes are done (Lermen et al.).

## 10. Open weights and policy

- Sayash Kapoor et al. (2024). *On the Societal Impact of Open Foundation Models*. arXiv:2403.07918. https://arxiv.org/abs/2403.07918  
  Framework for the marginal risk of open foundation models; a balanced way to think about abliteration.
- Elizabeth Seger et al. (2023). *Open-Sourcing Highly Capable Foundation Models: An evaluation of risks, benefits, and alternative methods for pursuing open-source objectives*. arXiv:2311.09227. https://arxiv.org/abs/2311.09227  
  Risks and benefits of open-sourcing highly capable models, and alternatives.
- Anthropic (2024). *Responsible Scaling Policy*. https://www.anthropic.com/news/anthropics-responsible-scaling-policy  
  Cited by Arditi et al. when discussing the risks of their method.

## 11. Statistics used in the analysis

- Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. Journal of the American Statistical Association, 22(158), 209–212.  
  The confidence interval used for every refusal rate and accuracy here.
- Fawcett, T. (2006). *An introduction to ROC analysis*. Pattern Recognition Letters, 27(8), 861–874.  
  ROC curves and AUC for the detector.
- Kullback, S. & Leibler, R. A. (1951). *On information and sufficiency*. Annals of Mathematical Statistics, 22(1), 79–86.  
  KL divergence, used to measure how much the intervention changes the model's predictions.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum.  
  Cohen's d, used for how far apart harmful and harmless prompts sit along each layer's direction.

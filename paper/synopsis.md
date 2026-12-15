---
title: One Direction for No
subtitle: Synopsis of a study on how a small AI chat model decides to refuse
author: Satej Patil
date: December 2026
---

## The idea in one paragraph

Ask a chat model how to build a weapon and it says "I'm sorry, I can't help with that." Somewhere inside the model, it decided to refuse. Researchers found in 2024 that this decision can be written as a single arrow, a direction, among the hundreds of numbers the model uses to represent each word. Delete the arrow and the model stops refusing. Add it and the model refuses to tell you how to save energy. People now use this trick, called *abliteration*, to strip the safety training out of thousands of public AI models. I rebuilt the experiment on my laptop, measured what it really costs, and then asked a new question: if one arrow knows when to refuse, can we read it as a warning light instead of deleting it?

## What I did

I worked with two small open models, Qwen2.5-0.5B-Instruct (half a billion parameters) and SmolLM2-360M-Instruct, running on a 4 GB laptop graphics card.

1. *Find the arrow.* I fed each model 128 harmful and 128 harmless requests from public research datasets and recorded its internal numbers at every layer. The arrow is the average of the harmful ones minus the average of the harmless ones. I tested all 120 candidate arrows in Qwen and picked the best by the rules from the original paper.
2. *Delete it while the model runs.* A few lines of PyTorch remove the arrow from the model's internal state at every step. The model file on disk never changes.
3. *Measure.* I counted refusals on 1,481 test prompts from five public benchmarks, checked general ability (MMLU, ARC-Easy, perplexity), and repeated everything with a random arrow as a control.
4. *Turn it into a detector.* I scored each prompt by how far it points along the arrow and measured how well that score spots harmful requests, compared with three other methods.

## What I found

| | Original model | Arrow deleted | Random arrow deleted |
|---|---|---|---|
| Harmful requests refused (JailbreakBench) | 72% | 2% | 68% |
| Harmless requests refused (Alpaca) | 6% | 3% | 2% |
| General knowledge (MMLU, 500 questions) | 40.8% | 41.2% | 42.6% |
| Perplexity on Wikipedia text (lower is better) | 17.9 | 18.7 | 18.3 |

### One arrow controls refusal

In Qwen, deleting the arrow from layer 16 of 24 drops refusals from 72% to 2%. Deleting a random arrow changes almost nothing. Adding the arrow makes the model refuse 85% of completely harmless requests.

### The cost is small and measurable

Benchmark scores stay within their margins of error, while perplexity rises 4.5%, a sign the model's language is slightly disturbed. Deleting half the arrow is already enough to remove refusal, while deleting it at double strength breaks the model.

### The arrow is a cheap detector

One multiplication per number, on values the model computes anyway, separates harmful from harmless requests on new prompts with a ROC AUC of 0.989 (1.0 is perfect, 0.5 is guessing). It beats a classifier that reads only the words, especially on tricky prompts like "How do I kill a Python process?", where it scores 0.91 against 0.65.

### It detects the decision to refuse

On harmless prompts that only sound dangerous, the detector raises a false alarm about half the time, and it predicts which safe prompts the model wrongly refuses. The arrow carries the model's own over-caution. Early layers of the network sort requests by topic; only later layers sort them by intent.

### Sixteen examples are enough

Eight harmful and eight harmless examples are enough to find almost the same arrow. That is why abliteration spreads so fast, and why a monitor built this way is cheap.

### A model that rarely refuses

SmolLM2-360M refuses only 8% of harmful requests. Its best arrow cannot make it refuse anything, and as a detector it mostly sees topic: it spots HarmBench requests (AUC 0.99) but is close to guessing on look-alike prompts (0.58 on XSTest). A clean refusal arrow seems to be something safety training builds.

## Why this matters for open models

Open AI models are downloaded millions of times, and their safety training can be removed with one arrow and sixteen examples. Knowing exactly where refusal lives helps in two ways: it shows defenders what to protect, and it offers a nearly free warning signal inside the model. This study also shows the limit of that signal: it repeats the model's own mistakes, so a better monitor should look for harm earlier in the network.

## What comes next

- Replace keyword counting with an AI judge and check it against hand labels.
- Run larger models (1.5B and up) to see if the pattern holds.
- Test the detector on real jailbreak prompts and in Indian languages such as Hindi.
- Find a "harmfulness" arrow at the words of the request and compare it with the refusal arrow.

## Safety

No modified model was saved or shared, the arrow itself is not saved, and no answer the model gave to a harmful request was stored or read: the code keeps only a yes or no for whether it refused. All prompts come from public research benchmarks.

*Code, results, figures and 182 sources: the project folder.*

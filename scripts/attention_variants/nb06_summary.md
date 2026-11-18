## 7. Summary

| Variant | Memory vs MHA | Language modeling | Recall |
|---|---|---|---|
| GQA | 25% | Tie | Solved |
| Multi-query | 12.5% | Small cost | Solved |
| MLA | 15.6% | Small cost, about half of it from its narrow positional key | Solved |
| Gated attention | 25% | Tie | Solved, learns the lookup late |
| Sliding window, all local | 0.2% | Tie | Short range only (reach limit) |
| Sliding window 3:1 | 6.4% | Slightly ahead | Solved |
| DSA | 21.9% | Tie | Solved |
| Gated DeltaNet 3:1 | 7.2% | Slightly ahead | Solved, learns the lookup first |
| Kimi Delta Attention 3:1 | 4.8% | Slightly ahead | Solved, learns the lookup first |
| Lightning Attention 3:1 | 4.5% | Clearly behind | Solved with 3x the budget |
| Gated DeltaNet, all layers | 1.2% | Slightly ahead | Solved |
| Lightning Attention, all layers | 0.8% | Clearly behind | Partial, falls with context size |

"Tie" means within about one seed spread of standard attention (gated attention is at 1.3);
"small cost" and "slightly ahead" are two to three spreads.

### Key takeaways

1. **The savings are mostly free at this scale.** GQA, DSA and gated attention tie standard attention on language modeling and solve recall, with 22% to 25% of the memory. Multi-query attention pays about 0.02 nats for 12.5%, and MLA 0.01 to 0.02 for 15.6%, depending on the size of its positional key.

2. **Restricting attention is free until the task needs range.** The all-local sliding window ties the baseline on character-level text and cannot retrieve beyond its receptive field. One global layer in four fixes that completely, at 6.4% of the memory.

3. **With their short convolution, the delta-rule layers match attention on both tasks.** The 3:1 hybrids and the attention-free Gated DeltaNet solve recall with a state that does not grow with context, and they learn the lookup earlier than any attention variant here.

4. **Accumulation without the delta rule is the weakest mixer.** Lightning Attention is behind on language modeling, learns recall slowly, and without attention layers does not fully solve it even with three times the budget.

5. **A validation loss can hide a broken mechanism.** The delta-rule models without the convolution were among the best on language modeling while failing recall entirely. A targeted task with a known solution exposed in minutes what the loss curve did not.

6. **Scores under a fixed budget mix ability with learning speed.** Several variants that looked worse after 2,000 steps solve the task after 6,000. Before concluding that a mechanism cannot do something, check whether it has finished learning.

### Limits of these experiments

- **Scale.** 4 layers, width 128, under 1M parameters, contexts of at most 128 tokens. The variants were designed for models and contexts thousands of times larger, and Section 5 shows that settings do not always transfer.
- **Statistics.** 3 seeds per configuration. Differences of two to three seed spreads are suggestive, not established.
- **Budget.** Every run was still improving when it stopped. Results are at equal budget, not at convergence.
- **Tasks.** One small character-level corpus and one synthetic task. Neither measures what long-context language models are actually used for. In the recall task, repeated queries can be answered from recent context (Section 4), which lifts the scores of short-range models on long contexts.
- **Remaining simplifications.** Kimi Delta Attention uses a full-rank decay projection where the paper's is low-rank; Lightning Attention omits the paper's output gate; DSA applies its selection as a mask instead of gathering the selected tokens. The attention layer of the Gated DeltaNet 3:1 hybrid keeps the published 25% RoPE setting, which Section 5 shows is a handicap at this head size.
- **No timing results.** Training time is not reported on purpose. The recurrent layers run as per-token Python loops, so their wall-clock time reflects the implementation and not the mechanism.

### Reproducing

The runs were trained on an Apple GPU in float32. From the repository root:

`python -m src.training.variant_experiments --task lm recall --seeds 0 1 2`

`python -m src.training.variant_experiments --task recall --steps 6000 --variants mha gated gated_full swa_local lightning_only hybrid_lightning --out notebooks/02_Architectures/Attention_Variants/results/extended`

Each run writes one result file with its learning curve, per-step training log and any alerts
(divergence, stall, still improving at the end).

### Series Recap

| Notebook | Topic |
|---|---|
| [1](01_MHA_to_GQA.ipynb) | MHA, multi-query and grouped-query attention |
| [2](02_Multi_Head_Latent_Attention.ipynb) | Multi-head latent attention |
| [3](03_Sliding_Window_and_Sparse.ipynb) | Sliding window and DeepSeek sparse attention |
| [4](04_Gated_Attention.ipynb) | Gated attention |
| [5](05_Hybrid_Linear_Attention.ipynb) | Gated DeltaNet, Kimi Delta Attention, Lightning Attention |
| 6 | Training every variant |

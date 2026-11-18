### What the recall results show

Every model starts on the same plateau, a mean accuracy of about 0.22. That is the score of a model
that has learned "the answer is one of the values in this sequence" but not which one. The variants
differ in **when** they leave that plateau and in **how far** they get afterwards.

**Solved at every context size.** MHA, GQA, MQA, the sliding window 3:1 mix, both delta-rule
hybrids and the attention-free Gated DeltaNet reach 97.8% to 100% even with 32 pairs. MLA and DSA
are at 98.2% for 32 pairs, each with two seeds at about 100% and one near 95%.

**The delta-rule models learn the lookup fastest.** They leave the plateau by step 400 in all
nine runs, ahead of MHA, GQA and MQA (steps 600 to 800), MLA and DSA (600 to 1,200), gated
attention (1,000 to 1,400) and the Lightning hybrid (1,200 to 1,600).

**Gated attention is late, not wrong.** It averages 95% at 32 pairs because one seed left the
plateau only at step 1,400 and was still climbing when training stopped. Section 6 follows it
further.

**Three variants fall short, for different reasons.**

- **Sliding window, all local** (9% at 32 pairs). The window can relay information across at most
  $4 \cdot (8 - 1) + 1 = 29$ tokens, and 32 pairs occupy 64. But the numbers above also contain a
  training effect: only one of the three seeds had left the plateau by step 2,000, which is why
  even 2 pairs score just 66% with a spread of 22 points.
- **Lightning Attention, all layers** (19% at 32 pairs, 80% at 2). Accuracy falls steadily with the
  number of pairs, the pattern expected from a fixed-size state that only accumulates. One seed
  never left the plateau.
- **Lightning Attention 3:1** (88% at 32 pairs, spread 16 points). Two seeds solve the task and one
  stopped at 65%, having left the plateau last.

For all three, a single number after 2,000 steps mixes what the mechanism can do with how quickly
it learns. Section 6 separates the two.

**Compared with language modeling, the ranking changes.** The all-local sliding window tied the
baseline there and fails here. One global layer in four (the 3:1 mix) restores recall completely,
which is the trade-off notebook 3 predicted from the receptive field alone.

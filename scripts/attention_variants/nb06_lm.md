### What the language-modeling results show

The baseline's seed-to-seed spread is about 0.007, so differences of that size are noise.

**Ties with standard attention.** GQA is 0.003 behind MHA while keeping 25% of the memory, and DSA
(+0.009) and the all-local sliding window (-0.001) are within about one spread. On this task,
sharing K/V heads or attending to only 8 tokens per layer costs nothing measurable.

**A small cost.** Multi-query attention (+0.018) and MLA (+0.022) are two to three spreads behind,
for 12.5% and 15.6% of the memory. The multi-query result matches the direction reported in the
GQA paper for a single K/V head. MLA's number needs a caveat: Section 5 shows that about half of
its gap comes from its narrower positional key at this model size, and its own spread (0.011) is
the largest in the table.

**Slightly ahead of standard attention.** The sliding window 3:1 mix (-0.018), both delta-rule
hybrids (-0.014 and -0.015) and the attention-free Gated DeltaNet (-0.019) all finish a little below MHA, and
gated attention (-0.009) marginally so. These gaps are two to three spreads. Character-level text
with a 128-character context rewards local structure, which is exactly what a short window or a
recurrent state provides, so this should not be read as these layers being better in general.

**Clearly behind.** Both Lightning Attention models are 0.06 to 0.08 worse, roughly ten spreads.
Their rate of improvement at the end of training (printed above) is in the same range as the
other variants', so the gap is not obviously closing.

Two limits on all of this:

- **Equal budget, not convergence.** Every variant was still improving when training stopped. The
  comparison is fair because the budget is the same, but none of these numbers is a converged loss.
- **This task cannot show long-range costs.** Nothing here requires looking far back, so variants
  that give up long-range access look free. The all-local sliding window keeps 0.2% of the memory
  and ties the baseline. The next task is where that bill arrives.

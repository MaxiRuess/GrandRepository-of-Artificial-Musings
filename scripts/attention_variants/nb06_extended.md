### What more training changes

**The control does not move.** Standard attention is at 100% with either budget, so the longer
schedule by itself changes nothing for a model that had already solved the task.

**Two shortfalls were only slow learning.** Gated attention reaches 100% at every context size in
all three seeds, with either RoPE setting, and so does the Lightning Attention 3:1 hybrid. Their
scores in Section 4 (73% to 95% at 32 pairs, with large spreads) measured how late they left the
plateau, not what they can do. The seed-to-seed spread disappears once every seed has had time.

**Lightning Attention in every layer improves a lot and still falls short.** At 32 pairs it goes
from 19% to 58%, and at 2 pairs from 80% to 99%. But accuracy still drops steadily as pairs are
added (99%, 96%, 90%, 78%, 58%), and the three seeds end far apart at 32 pairs (38%, 50%, 87%). Two
of them were still gaining several points per thousand steps at the end. So part of the remaining
gap is training time and part looks like the capacity of an accumulate-only state, and this
experiment cannot say where the split lies.

**The all-local sliding window learns the short range and hits its reach limit.** With the longer
budget all three seeds leave the plateau (at steps 1,200, 2,400 and 3,000). The seed that left
first then stays flat at a mean accuracy of 0.73 from step 3,000 to step 6,000: 100% at 2 pairs,
99% at 4, 85% at 8, 51% at 16, 29% at 32. That profile is what a limited reach looks like: an 8-token window relays information across at
most 29 tokens through 4 layers, and accuracy falls as more of the pairs lie beyond that. It does
not fall to zero, partly because the most recent pairs are still within reach and partly because
of repeated queries (10% of queries at 32 pairs, see Section 4), which can be answered from the
recent context. The other two seeds were still improving and ended lower.

One caution about this comparison: the 6,000-step runs use a stretched learning-rate schedule, so
they are not the 2,000-step runs continued. The same seed can leave the plateau at a different
step under the two schedules (all-Lightning seed 0: step 1,000 against step 2,200). When a model
escapes a plateau is sensitive to details, which is one more reason to read single-budget scores on
this kind of task with care.

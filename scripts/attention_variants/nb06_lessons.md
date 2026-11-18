### The cases

**1. Delta-rule layers need the short convolution.** Without it, Gated DeltaNet and Kimi Delta
Attention stay on the plateau for the whole run, in all nine runs, including the hybrids that have
an attention layer. With it, they leave the plateau by step 400 and solve the task.

The reason is how the memory is addressed. To answer a query, a value token first has to know which
key came just before it. The state matrix is addressed by **content** only, so the layer has no way
to refer to "the previous token". Qwen3-Next's Gated DeltaNet passes $q$, $k$ and $v$ through a
depthwise causal convolution over the last 4 tokens, which does exactly this local binding, and the
Kimi Linear paper describes a short convolution on queries and keys. The Qwen form is used for
both layers here. Lightning
Attention has no convolution either but does learn the task, slowly: its fixed per-head decay makes
some heads remember only the last few tokens, which is another route to the same information.

Language modeling did not reveal the problem. With and without the convolution, the attention-free
Gated DeltaNet scores 1.581 and 1.583. Judged on validation loss alone, the broken model looked
like one of the best.

**2. The sparse-attention indexer needs position information.** With an indexer that sees content
only, DSA reaches a validation loss of 2.007 against 1.609 once part of the indexer's dimensions
carry RoPE. The paper's architecture figure shows RoPE applied partially to the indexer's queries
and keys; rotating half of them is the choice made here. The all-local sliding window gets 1.599 with the
same budget of 8 tokens, so the budget was never the issue: the content-only indexer could not
choose the recent tokens that character-level text depends on. Recall, where the right tokens are
identified by content, was hurt much less (67% against 98% at 32 pairs).

**3. A published ratio does not survive shrinking the model.** Qwen3-Next applies RoPE to 25% of
each head's dimensions. On its 256-dimensional heads that is 64 dimensions, or 32 rotation
frequencies. On the 16-dimensional heads used here it is 4 dimensions, or 2 frequencies, which
gives the layer only a coarse sense of position: 1.732 against 1.591 with RoPE on all dimensions.
A single-seed ablation run during this investigation (not stored in `results/`) removed each
ingredient of gated attention in turn: without the gate 1.718, without QK-norm 1.619, with full
RoPE 1.586. The gate was not responsible.

**A fourth check: MLA's positional key.** The same concern applies to MLA, whose decoupled
positional key is half the head size, as in DeepSeek: 8 dimensions or 4 frequencies here. Doubling
it to 16 dimensions moves the language-modeling loss from 1.622 to 1.613, about half of MLA's gap
to standard attention (1.601). The effect is in the same direction as for gated attention but much
smaller, and with spreads of 0.008 to 0.011 the two MLA settings are not clearly separated. Recall
is solved either way.

### What made them visible

- **Evaluation during training, not only at the end.** A flat accuracy curve at 0.22 across three
  seeds is recognizably different from a model that is slowly improving.
- **A check against what the mechanism should be able to do.** Two pairs fit in any of these states,
  so 50% accuracy at $P = 2$ could not be a capacity limit. That ruled out the tempting explanation
  ("a fixed-size state cannot do recall") and pointed at the implementation.
- **A task with a known solution.** On language modeling a weaker model is just a slightly higher
  loss. On recall, the plateau has a signature that can be read off the training loss.

These are artefacts of building small replicas, not properties of the published models. They
are a reminder that a scaled-down reimplementation can differ from the original in ways that a
single validation number does not show.

# The Grand Repository of Artificial Musings
Welcome, brave soul, to the cavernous depths of The Grand Repository of Artificial Musings, where deep learning models frolic in the boundless meadows of computation, and architectures stand as monuments to human ingenuity (and stubbornness).

## Our Mission
To boldly go where no tensor has been gradient-descented before, embarking on quests to decipher the cryptic whispers of data. Here, in this digital coliseum, models clash in the arena of accuracy, battling overfitting dragons, under the watchful eyes of their creators (who are, frankly, just here to see if anything catches on fire).

## What's Inside?
- Architectural Wonders: Gaze upon layers stacked upon layers, in designs inspired by the tower of Babel, yet somehow more confusing. We've got architectures so cutting-edge, they're basically the digital equivalent of trying to balance on the edge of a razor blade. Fun!
 - Experiments of Dubious Honor: Dive into folders where projects teeter on the edge of genius and madness. These are the Frankensteins of the machine learning world, stitched together with hope, duct tape, and an unhealthy dose of "Let's see what happens."

## Featured Series: Attention Variants
Six notebooks in [`notebooks/02_Architectures/Attention_Variants`](notebooks/02_Architectures/Attention_Variants) implement, explain and measure the attention mechanisms used in current LLMs. The code lives in `src/models/` and is shared with the model replications in `notebooks/07_Model_Replications`.

| Notebook | What it covers |
|---|---|
| [01 MHA to GQA](notebooks/02_Architectures/Attention_Variants/01_MHA_to_GQA.ipynb) | Multi-head, multi-query and grouped-query attention, and what the KV cache is |
| [02 Multi-Head Latent Attention](notebooks/02_Architectures/Attention_Variants/02_Multi_Head_Latent_Attention.ipynb) | Caching a compressed latent instead of keys and values (DeepSeek) |
| [03 Sliding Window and Sparse](notebooks/02_Architectures/Attention_Variants/03_Sliding_Window_and_Sparse.ipynb) | Local windows, local/global mixes and DeepSeek Sparse Attention |
| [04 Gated Attention](notebooks/02_Architectures/Attention_Variants/04_Gated_Attention.ipynb) | Output gate, QK-norm and partial RoPE (Qwen) |
| [05 Hybrid Linear Attention](notebooks/02_Architectures/Attention_Variants/05_Hybrid_Linear_Attention.ipynb) | Delta rule, Gated DeltaNet, Kimi Delta Attention, Lightning Attention |
| [06 Training Comparison](notebooks/02_Architectures/Attention_Variants/06_Training_Comparison.ipynb) | Every variant trained on the same small tasks, to see what each saving costs |
Run the [inference benchmark](scripts/attention_variants/README.md#inference-benchmark) to compare prefill, cached decode, and retained state at matched context lengths.

## Why Visit?
- For Science! Because nothing screams "progress" like a model trained over the weekend consuming the energy of a small star.
- For Glory! Occasionally, amidst the chaos, something miraculous happens, and it actually works.
- For Laughs! Because if we're not crying over the exploding gradients, we might as well be laughing.

## Disclaimer
Enter at your own risk. The creator is not responsible for lost data, lost sanity, or accidental AI uprisings. Bring your own computational resources, a sense of humor, and an appreciation for the chaotic beauty of machine learning.

Remember, in the Grand Repository of Artificial Musings, every commit is an adventure, every pull request a saga. May your epochs be few and your learning rates be judicious.

>If you're like me and Sarcasms is not your strong suit, this is supposed to be ironic or at least funny.
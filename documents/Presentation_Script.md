# Where the Bits Matter: Presentation Script (15 minutes)

It runs about 14 minutes at a normal speaking pace (about 130 words a minute), which leaves roughly a minute for slowing down or a transition. Each slide has a target time. Lines in *[brackets]* are stage directions; don't read them aloud.

---

## Slide 1: Title (0:40)

"Good morning, everyone. We're Ernesto, Aditya and Ushnesha, and our project is called **Where the Bits Matter**.

The idea is simple. When we compress a large language model to make it cheaper to serve, the usual approach treats every part of the model the same way. We asked what happens if we first **measure** which parts actually matter, and then spend extra bits only there.

Here's the short answer. On Llama-3-8B, our approach gives a model that is smaller, more accurate and more robust than standard 4-bit compression, at the same speed. We also compressed the KV cache 4.2 times, but that part still needs a custom GPU kernel before it's fast. I'll walk you through both."

---

## Slide 2: The problem (1:20)

"Let's start with why this matters. Serving LLMs is limited by GPU memory. Llama-3-8B in 16-bit takes **16 GB just for its weights**. On top of that, every user's conversation needs a KV cache, which is the model's memory of the tokens it has already seen. At 7,000 tokens, that's another **0.9 GB per user**.

Today's standard tools are uniform. GPTQ and AWQ give every layer 4 bits, and KIVI gives every cached token 2 bits. Earlier adaptive methods like HAWQ, H2O and ZipCache do choose different precisions, but they decide using cheap proxies.

Two things are new in our work. First, we measure damage **at the model's output**. Second, our token score **doesn't need attention weights**.

*[Point to the chart.]* This chart shows why it's worth doing. We compressed each part of the model to 4 bits, one at a time, and measured how much the output changed. The damage is very uneven. The output layer alone causes 19% of it, layer 1 causes 12%, and layer 31 about 9%. **Three parts out of 129 cause 35% of the damage**, while the middle layers hardly matter.

That gives us three research questions. **RQ1:** if we give more bits only where they matter, do we beat uniform 4-bit? **RQ2:** if we keep only the important tokens precise, can the KV cache shrink safely? **RQ3:** do both ideas work together without slowing the model down?"

---

## Slide 3: System overview (1:20)

"Our system has two paths.

*[Point to the top row.]* **Path 1 handles the weights.** It runs once, offline, before serving. We measure each part's importance, which takes about 6 minutes. Then we allocate 4, 8 or 16 bits to each part, compress with GPTQ or AWQ, and serve the result with **standard, unmodified vLLM**.

*[Point to the bottom row.]* **Path 2 handles the KV cache**, and it runs at every new token. We keep the newest 128 tokens and the first 4 tokens at full precision. We score the older tokens, keep the top 10% precise and shrink the rest to 2 bits. Then we unpack each layer's cache when that layer needs it.

Three challenges shaped this design, shown in orange. **Challenge 1:** a quick local error check guesses wrong. Its correlation with the real output damage is only 0.41, so we had to measure at the output. **Challenge 2:** GPUs are slow when precisions are mixed inside one block, so we assign bits per GPU block, and the cache uses just two levels. **Challenge 3:** unpacking the cache costs time at every step, which is why a fast kernel is our next step.

The orange boxes are what we built. The dashed box, vLLM, is an existing system we used unchanged."

---

## Slide 4: Idea 1, weights (1:30)

"Here's the weight idea in three steps.

**Step 1:** we split the model into **129 parts**. These are the blocks the GPU already runs together: in each of the 32 layers, the fused QKV projection, the output projection, the fused gate-up projection and the down projection. That's four per layer, plus the final output layer. Choosing parts this way means mixed precision never splits a GPU kernel.

**Step 2:** we compress one part at a time to 4 bits and measure the **KL divergence** between the compressed model's output and the original's. That gives us a real importance score for each part.

**Step 3:** we spend the memory budget. Each part gets 4, 8 or 16 bits, and we pick the combination with the least total damage that fits the budget. That's a **knapsack problem**, and we solve it exactly.

*[Point to the grid.]* This is the result at a 5.5 GB budget. Each square is one part, layers 0 to 31 from left to right, and orange means 8 bits. The allocator gives 8 bits to the QKV projections in the early layers, a few output projections in the middle, and the down projections in layers 1 and 31. Those are the hot spots we saw on the previous slide.

**The trick:** standard GPTQ leaves the output layer at 16 bits. Our measurements show we can drop it to 8 bits almost for free, and that saving pays for the early layers. That's how we end up **smaller** than standard 4-bit and still more accurate."

---

## Slide 5: Idea 2, KV cache (1:10)

"Now the KV cache. *[Point to the strip.]* This strip is one conversation's memory, with the oldest token on the left.

The blue tokens always stay at full precision: the first 4 tokens, which act as attention sinks, and the newest 128 tokens. Most of the older tokens, in gray, are shrunk to 2 bits. The orange tokens are the **top 10%** that our score chose to keep precise.

**How do we score a token?** Every token already stores a key vector, and its size, the norm, is free to read. A small linear model combines the key norms from all 32 layers into one score. We trained it on measured importance: we shrank each token on its own to 4 bits and measured how much the output changed, over 5,120 WikiText-2 tokens.

**Why not use attention scores?** They do rank slightly better, with a rank correlation of 0.34 against our 0.29. But fast attention kernels like FlashAttention never write those scores out, so using them isn't free. Key norms are."

---

## Slide 6: Setup (0:45)

"Briefly, the setup. We used one A100 with 80 GB on ASU's Sol cluster, and Llama-3-8B-Instruct.

For calibration we used Pile-val, and we **never** used WikiText-2, so our perplexity numbers aren't contaminated by calibration data. To test quality we used WikiText-2 perplexity, MMLU zero-shot, a passkey retrieval test at 2K and 7K tokens, and 200 HotpotQA questions from LongBench.

We compare against uncompressed 16-bit, standard 4-bit GPTQ and AWQ, an all-2-bit cache, random and position-based choices, and the quick local check.

Since the proposal we changed three things. We use real measurement instead of a quick check, two cache levels instead of 2, 4 and 8 bits, and we haven't built the kernel yet. On the team, I led the weights, Ernesto did the KV cache and the pipeline, and Aditya did the benchmarks."

---

## Slide 7: Result 1, weights (1:40)

"First result, RQ1. *[Point to the chart.]* This shows perplexity against model size, where lower is better. The squares are standard 4-bit, and each dot is one of our models at a different budget.

Look at the blue line, our GPTQ version. At **5.5 GB** we get a perplexity of **8.59**. Standard GPTQ 4-bit gets **8.98** while using **more** memory, 5.7 GB. So our model is both smaller and more accurate. Our AWQ version, in orange, does even better and approaches the uncompressed 8.25 as the budget grows.

On MMLU, our GPTQ model scores **63.7% against 61.9%**, which is +1.8 points. The two AWQ versions tie.

Speed matters just as much. Because we assign precision per GPU block, vLLM runs our model **unchanged**: 4.8 milliseconds per token against 4.9 for standard 4-bit, while uncompressed takes 10.8.

So for RQ1, the answer is yes. Spending bits where they matter beats uniform 4-bit on size and quality, and matches its speed."

---

## Slide 8: Result 2, robustness (1:30)

"This was our most surprising finding.

Normally, text starts with a special beginning-of-text token. When we evaluated **without** it, *[point to the bars]*, the uncompressed model scores 7.5 and ours scores 7.7, so it barely moves. Standard 4-bit **collapses to 58.2**. The quick local check fails too, at 57.8, and a random choice gets 82.

With the start token, all these models score between 8.6 and 9.0. **The usual benchmark hides this failure completely.**

We traced the cause. Standard 4-bit compresses one critical part, the **down projection in layer 1**, too hard. If we restore just that part, which is 0.7% of the weights, perplexity goes from **58.2 back to 7.8**.

Our output measurement ranks that part as the **second most important** in the model, so our allocator always protects it. A quick local check misses it.

The takeaway: measuring importance at the output finds the few parts that keep the model stable, and quick checks don't."

---

## Slide 9: Result 3, KV cache (1:25)

"Now RQ2, the KV cache.

*[Left chart.]* On passkey retrieval, where a number is hidden in 7,000 tokens of filler, our top-10% policy finds it **100% of the time**, the same as uncompressed. Keeping a random 10% gets 85%, and all-2-bit gets 80%. So our score really does find needles.

The cache is **4.2 times smaller**: 897 MiB down to 216 MiB at 7K tokens.

*[Right chart.]* But I'll be honest about HotpotQA, where the model answers questions over long documents. Our policy scores 42.9 F1, random scores 42.5, and **plain all-2-bit scores 43.5, using less memory**. The difference between our policy and all-2-bit is −0.6 F1, with a 95% confidence interval from −2.7 to +1.5, so it's within noise. Our score adds nothing on this task.

Our interpretation is that key norms find **unusual** tokens, like a random number planted in filler. They don't find the tokens a particular **question** needs. That points us toward a question-aware score."

---

## Slide 10: Result 4, combined (1:40)

"Finally, RQ3: both ideas together, on a 50-question HotpotQA subset. These first 50 questions are harder, so uncompressed scores 40.8 here instead of 47.1.

*[Walk down the table.]* Our GPTQ weights alone lose 1.5 F1, and our cache alone loses 6.5. If those losses simply added up, we'd expect −8. Combined, we actually lose **−12**. **The losses compound.**

Is it our scorer's fault? No. Swapping in plain all-2-bit memory shows the same effect: −10.5 against the −7.2 expected from adding them. With AWQ weights the losses add up roughly as expected, −9.6 against −10.1. So the interaction seems tied to the GPTQ weights combined with a quantized cache, and we don't know the cause yet. Finding it is on our plan.

*[Point to the right side.]* On the systems side, the combined model needs **5.7 GB** for a 7K-token conversation, against **16.9 GB** uncompressed, about **3 times less memory**. It still finds 95 to 97% of the passkeys. But without a custom kernel, generation is **2.5 times slower** than an uncompressed cache, 27 to 69 milliseconds per token, both measured in Hugging Face."

---

## Slide 11: What we learned (0:30)

"To summarize what we learned. First, **a few parts matter most**: 3 of 129 cause 35% of the damage. Second, **how you measure importance is key**: a quick local check is no better than random. Third, **mixed precision is only free if it fits the GPU**: per-layer bits cost nothing, but per-token bits need a kernel. Fourth, **token importance has to depend on the question**. And fifth, **when we combine both ideas, the losses compound**, and the cause is still open."

---

## Slide 12: Conclusion and next steps (0:50)

"Our message is: **measure first, then spend the bits.**

Three numbers sum it up. We get 8.59 against 8.98 perplexity while using less memory. We gain 1.8 points on MMLU at the same speed. And without a start token, our model holds at 7.7 while standard 4-bit fails at 58.2.

Per-layer quantization works **today**, in unmodified vLLM. Per-token quantization keeps hidden facts but not answers, and together the two cut memory 3 times.

Before Phase 3 we plan four things: a **custom GPU kernel** for the 2-bit cache, a **question-aware token score**, **ablations** on the 10% kept, the window size and the bit levels, and finding **why the combined losses compound**. If time allows, we'll also test a second model and longer contexts.

Thank you. We're happy to take questions."

---

## Likely questions, with short answers

- **"Why KL divergence and not perplexity for importance?"** KL compares the full output distribution against the original model, so it's more sensitive and needs fewer calibration tokens. Eight Pile-val blocks of 2,048 tokens take about 6 minutes.
- **"Isn't the knapsack expensive?"** No. There are only 129 items with 3 choices each, so it solves instantly.
- **"Why only 4, 8 and 16 bits?"** Those are the precisions vLLM's kernels support efficiently. 3-bit or 2-bit weights would need custom kernels and would lose the "unmodified vLLM" benefit.
- **"Is the no-start-token case realistic?"** Yes. It comes up with chunked documents, sliding windows, and APIs or templates that strip the start token. The bigger point is that standard benchmarks can hide fragility.
- **"Why is the 50-question F1 lower than the 200-question F1?"** The first 50 questions happen to be harder. Every row in that table uses the same subset, so the comparisons are fair.
- **"Why not just use attention scores, like H2O?"** FlashAttention never materializes them, so you'd pay for an extra pass. Their rank advantage is also small: 0.34 against 0.29.
- **"Where does the 2.5× slowdown come from?"** We unpack each layer's 2-bit cache back to 16-bit in PyTorch at every step. A fused kernel would read the 2-bit cache directly.

---

## Suggested speaker split (if presenting as a team)

- **Ushnesha:** slides 1–4, 7–8 (problem, overview, weights, weight results)
- **Ernesto:** slides 5, 9–10 (KV cache, KV and combined results)
- **Aditya:** slide 6 plus the speed numbers, then slides 11–12

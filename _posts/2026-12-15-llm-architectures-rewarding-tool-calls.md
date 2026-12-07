---
title: "LLM Architecture Refresh [10]: Rewarding Tool Calls"
date: 2026-12-15 09:00:00 -0800
categories: [LLM Architecture Refresh, Tool Use]
tags: [tool-calling, function-calling, reinforcement-learning, grpo, sft, bfcl, lora, qwen, pytorch]
description: >-
  Can a reward teach a small model better tool-calling decisions, and does it
  add anything over showing it the right answers? I point post 8's GRPO loop
  at post 9's tool-calling model and test it against a shuffled-reward
  control and SFT on the same prompts. RL learned to read the one tool it's
  offered, but SFT on the same prompts did better on our tasks and trained
  far faster, and on BFCL neither comes out ahead.
math: true
pin: false
published: false
---

{% include hl-legend.html %}

In [post 9](/posts/llm-architectures-teaching-tool-calls/) I used supervised fine-tuning (SFT), training on examples of the right answer, to teach a small language model to call tools. It worked, but the model also picked up some bad habits, especially around deciding when not to call a tool.

This time I wanted to see whether **reinforcement learning** (RL), training with a reward instead of right answers, could fix those habits. More to the point, would learning from a reward work better than simply showing the model the right answers?

I reused the GRPO (Group Relative Policy Optimization) training loop from [post 8](/posts/llm-architectures-learning-from-rewards/), rewarded correct tool calls and correct decisions not to call, and compared the result against two controls: the same training with the rewards shuffled at random, and SFT on the same prompts.

<mark class="hl hl-takeaway" id="hl-b8338f" markdown="span">The result surprised me. RL worked, but SFT on the same prompts worked even better on our tasks, and trained much faster. On BFCL, an outside benchmark the model never trains on, neither came out clearly ahead.</mark><label class="hl-mark hl-takeaway" for="hl-b8338f-n" title="Note"></label><input type="checkbox" class="hl-tog" id="hl-b8338f-n"><span class="hl-note hl-takeaway" markdown="span">Given the gap between RL and SFT in my experiments, in practice, when we need to select RL vs SFT, it needs some careful considerations, and that is the key learnings in this post.</span>

## From demonstrations to a reward

In post 8 I used GRPO to teach a small model two-digit multiplication. For each problem the model wrote eight answers, a program scored each one, and GRPO pushed the model toward the answers that beat their group's average.

In post 9 I tried the older approach. Instead of scoring the model's attempts, I showed it examples of good tool calls, from ToolACE's conversations ([Liu et al.](#references)). That experiment used Qwen2.5-1.5B, the **base model**: pretrained on text, with no chat tuning. Untrained, it never wrote a call between the `<tool_call>` tags the prompt asks for. After SFT it was right on 692.7 of our 800 test tasks that need a call, 86.6%, on average over three training runs ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#what-sft-gives-the-base-model)). It also copied some habits along with the skill:

- **It almost never declines on our tasks.** Where none of the offered tools fits, the right answer is to make no call, and the three SFT runs declined on only 1, 0 and 1 of 200 such tasks.
- **Offered one function, it rarely calls.** BFCL, the Berkeley Function Calling Leaderboard, sorts its items by how many functions it offers and how many calls it expects: `simple` offers one function and expects one call, `parallel` offers one and expects several calls in one reply, `multiple` offers several and expects one call, and `parallel_multiple` offers several and expects several. On the two that offer one function it was right on just 8.0% of `simple` and 10.2% of `parallel`, against 69.3% of `multiple` and 65.9% of `parallel_multiple`.
- **It declines every BFCL irrelevance item**, 216 of 216 on every run. An **irrelevance** item offers functions none of which should be called, so declining is the right answer. In this version of BFCL those items offer one function too, so this looks like the same habit, declining whenever BFCL offers one option, landing where it happens to be right.

For Qwen2.5-1.5B-Instruct, the chat-tuned version of the same model, post 9 traced the one-function habit to the training set. Every training row that offered a single tool was a row where the assistant didn't call, and leaving those rows out raised right answers on BFCL's one-function call items by 43.6 points ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#the-one-tool-rerun)). I didn't repeat that experiment with the base model, so I can't say whether the same training data explains its habit.

<mark class="hl hl-takeaway" id="hl-fb436e" markdown="span">Still, the results raised a question: could RL teach the model to judge whether a tool fits the request, instead of deciding by how many tools are offered? A reward could raise the score on BFCL's `simple` items in two ways. In the first, the model looks at the one tool it's offered, its name and its description, and works out from them what the tool does. If that's what the user asked for, it calls the tool, and if it isn't, it declines. That's what I mean by **read the tool**. In the second, it still decides by how many tools are offered and only turns its habit around: where it used to make no call whenever it was offered one tool, it now always calls. I'll call this **flip the rule**. That also gets `simple` right, since every `simple` item needs a call, but it gets every one-tool item that should be declined wrong. Both look like progress on the items that need a call. Telling them apart needs prompts that offer one tool where the right answer is sometimes a call and sometimes not, and a way to be sure the model couldn't have found the answer without reading what the tool does ([§2](#the-task-set)).</mark>

### Why start from the base model after SFT? {#why-this-start}

RL needs something to learn from. With GRPO, each prompt gets a **group** of sampled replies, and the reward teaches only on a **mixed group**, one where some replies are right and some wrong. When all eight are right, or all eight wrong, there's no difference between them to learn from.

Sampled eight times on each of 400 training tasks that need a call, the base model after SFT gave a mixed group on 42.5%, 49.3% and 43.0% of them across its three runs. The instruct model after SFT gave one on 31.5%, 31.8% and 27.0% ([post 9 §6](/posts/llm-architectures-teaching-tool-calls/#ready-for-rl)). For the base model, as in post 9, those figures count a call whose JSON was written without the `<tool_call>` tags as a call.

So RL starts from the base model after SFT, which the rest of the post calls **the start**. <mark class="hl hl-insight" id="hl-4a2ca0" markdown="span">More mixed groups weren't proof that it would end up better after RL, but they made it the more promising place to begin.</mark> A short check run before any training confirmed there was enough to work with: on the one-tool tasks that need a call, described next, 56 of the seed 1 start's 100 groups were mixed, more than the run needed ([§3](#the-gate) has the arithmetic).

### The experiment {#the-experiment}

I kept post 8's GRPO loop and replaced its multiplication checker with post 9's tool-call checker. For each prompt the model samples eight replies. A reply earns 1 if its call does what the reference call does when both are run (post 9's **execution match**), or, on a task where no tool fits, if it declines, as long as it's a real reply that ends its turn. Everything else earns 0. Each run trains for 170 steps of 16 prompts, and every run is repeated three times with different random seeds ([§1](#the-loop-on-tool-calls)).

The central test is deliberately simple: offer the model one tool, and see whether it decides correctly to call it. Some requests need that tool and others don't. <mark class="hl hl-takeaway" id="hl-59be72" markdown="span">The trickiest are **near misses**, where the tool belongs to the right app but does a different operation. Asked to move "Coffee with Ben Carter" to March 21st and offered only `cancel_calendar_event`, the model should decline: it's a calendar tool, but it cancels events, and the request is to move one. To get that right, the model has to read what the function does, not just recognize the word calendar.</mark>

I compare three ways of training from the same start:

1. **RL with the real reward**: learn from whether each reply is right.
2. **The shuffle control**: the same loop, with each group's rewards shuffled among its replies. If this improves as much, the reward isn't what's doing the work.
3. **SFT on the same prompts**: show the model the right answer to each prompt RL drew, instead of a reward.

<mark class="hl hl-takeaway" id="hl-785120" markdown="span">The two controls answer different questions. RL against the shuffle control asks whether RL learned anything from the reward. RL against SFT on the same prompts asks whether a reward is the better way to learn from these prompts.</mark>

![Diagram. A box for the start, post 9's base model after SFT (Qwen2.5-1.5B with post 9's adapter merged, one per SFT seed), fans out to three arms: the shuffle control (green; 170 steps; batch: 16 prompts x 8 replies, each group's rewards shuffled among its replies), RL (orange; 8 replies per prompt, reward 1 if right, 0 if not; 170 steps; batch: 16 prompts x 8 replies) and SFT on the same prompts (purple; the 2,720 prompts RL drew with the right answers; 170 steps; batch: 16 rows (1 epoch)); the start is also scored untrained, the baseline (blue). Every model is scored greedy on three tests: our tasks (800 need a call, 200 no tool fits), our one-tool test (1,000 items, 500 where the tool fits and 500 where it doesn't) and BFCL (1,116 items, never trained on; the transfer comparison reads 540 that need a call and 216 irrelevance). Brackets mark the two comparisons: RL against the shuffle control, did the reward matter? RL against SFT on the same prompts, is a reward the better way to learn from these prompts? Three seeds; seed N of every arm starts from SFT seed N.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/experiment-design-light.png){: .light width="1000" height="498" }
![Diagram. A box for the start, post 9's base model after SFT (Qwen2.5-1.5B with post 9's adapter merged, one per SFT seed), fans out to three arms: the shuffle control (green; 170 steps; batch: 16 prompts x 8 replies, each group's rewards shuffled among its replies), RL (orange; 8 replies per prompt, reward 1 if right, 0 if not; 170 steps; batch: 16 prompts x 8 replies) and SFT on the same prompts (purple; the 2,720 prompts RL drew with the right answers; 170 steps; batch: 16 rows (1 epoch)); the start is also scored untrained, the baseline (blue). Every model is scored greedy on three tests: our tasks (800 need a call, 200 no tool fits), our one-tool test (1,000 items, 500 where the tool fits and 500 where it doesn't) and BFCL (1,116 items, never trained on; the transfer comparison reads 540 that need a call and 216 irrelevance). Brackets mark the two comparisons: RL against the shuffle control, did the reward matter? RL against SFT on the same prompts, is a reward the better way to learn from these prompts? Three seeds; seed N of every arm starts from SFT seed N.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/experiment-design-dark.png){: .dark width="1000" height="498" }

_The experiment in one picture: one start, three ways to train from it, and the three tests every model is scored on. Each way of training is an **arm**, and the start, scored untrained, is a fourth, the baseline. Every model is scored **greedy**: each reply is its single most likely continuation. The two brackets are the two comparisons above. Seed $$N$$ of every arm starts from SFT seed $$N$$, so each seed's runs form a matched set._

Three sets of data are involved, each with one job, and no model ever trains on a test:

| Data | What it's for |
|---|---|
| ToolACE's tool-calling conversations | post 9's SFT, which made the start |
| **train** splits from my task generators: post 9's 5,000 training tasks, which post 9 generated but set aside unused, and 2,000 one-tool training items | this post's training: RL, the shuffle control and SFT on the same prompts all draw their prompts from them |
| our tasks, our one-tool test and BFCL | scoring every model, once, at the end |

So the start learned tool calling from ToolACE, and everything this post trains it further on is new to it. Each RL step draws 16 prompts from the train splits at fixed weights per kind of task ([§3](#what-each-step-trains-on)), so a run sees 2,720 prompts, each at most once: about 408 of the 1,000 one-tool items where the tool fits, about as many of the 1,000 where it doesn't, and the rest from post 9's tasks, a different subset for each seed. RL gets only the prompt, and the reward checks its replies against the reference call; SFT on the same prompts trains on exactly those 2,720, with the reference answers written out.

Our tasks and our one-tool test both come from my own task generator, but they ask different questions:

| | **Our tasks** (from post 9) | **Our one-tool test** (new in this post) |
|---|---|---|
| tools offered per item | 3 to 5 | exactly 1 |
| the 1,000 test items | 600 choose+fill and 200 tricky arguments, which need a call; 200 where no tool fits | 500 where the one tool fits; 500 where it doesn't, 250 of them near misses |
| the question | can the model pick the right tool, fill its arguments, and decline when none fits? | offered one tool, does the model read what it does, and call only when it does the job? |
| why it's here | the same test as post 9, so the start and every arm are scored as post 9 scored them | post 9's tasks always offer 3 to 5 tools, so a habit about prompts with one tool can't show on them ([§2](#the-task-set)) |

Two of those tests carry the one-tool question, and they don't measure the same thing. **Our one-tool test** is 1,000 held-out items, each offering a single tool, 500 where that tool fits and 500 where it doesn't. **BFCL** is never trained on, and its one-function items are 540 that need a call and 216 irrelevance items. The start errs in opposite directions on the two. On our one-tool test it calls too often: on 458 to 492 of the 500 items where the tool fits, and also on 322 to 441 of the 500 where it doesn't. On BFCL it calls too rarely, on 10.1% of the one-function items that need a call. So post 9's one-function habit shows only on BFCL, and whether RL reads the tool is answered on our test, where the start's problem is calling too much ([§3](#the-start)).

### What I found {#the-short-version}

**1. RL learned when to call a tool, and when not to.** The biggest improvement was in **discrimination**: the call rate where the offered tool fits minus the call rate where it doesn't, in percentage points. I measured it on the items where the model has to read the tool to make the right decision.

<mark class="hl hl-takeaway" id="hl-14763d" markdown="span">On our one-tool test, discrimination jumped from the start's +9.7 to +93.1, with a 95% confidence interval of +90.8 to +95.2. I estimated this interval by resampling the test items 10,000 times ([§4](#seeds)), so it captures the uncertainty from which test items happened to be drawn.</mark> I measured variation across training runs separately, with three seeds.

The model didn't just learn to call more often. It got much better at turning down the wrong tool. Across all 1,000 items of the one-tool test:

- where the tool fits, its call rate went from 95.8% to 98.9%;
- where the tool doesn't fit, it dropped from 79.7% to just 3.8%.

These whole-test rates include easier items a model can decline without reading the tool, so they don't subtract to the +93.1 above, which uses only the reading-required items and counts each of the 17 jobs the requests ask for equally.

The improvement held on near misses too, where the tool belongs to the right app but does the wrong operation: discrimination there reached +92.2. For comparison, always calling or never calling scores 0. A rule that calls whenever the tool belongs to the request's app scores +41.5 on the reading-required items, so RL's +93.1 means it read more than the app. On the near misses, where the app is always right, that rule scores 0, so RL's +92.2 there means it read what the tool does ([§6](#the-verdict)).

On our tasks where no tool fits (post 9's test set, with several tools on offer), the trained model declined 195, 196 and 183 of 200 across the three seeds, against the start's 1, 0 and 1.

**2. The reward made the difference.** To check that the improvement really came from the reward, I trained the shuffle control: the same setup, with each group's rewards shuffled among its replies. It kept the training loop as it was, even how many replies in each group were rewarded, and lost only which reply earned the reward.

The result was clear: the shuffle control improved on nothing. Compared with it, RL was right on 10.1 percentage points more of our tasks that need a call, and declined on 95.3 points more of the ones where no tool fits.

The three seeds agreed on every measure I fixed before training, with one exception, the call rate where the one tool fits: there seed 2's RL called slightly less than its shuffle control, and on the near-miss items seed 3's did too ([§6](#does-the-reward-matter)).

That's strong evidence that the model improved because it learned from the reward, rather than simply from going through more training. The evidence is against the shuffle control, though: it doesn't show that every part of the recipe was needed, or that this reward is the best one.

**3. The improvement carried over to BFCL, with a small tradeoff.** I also tested the model on BFCL, a tool-calling benchmark it never trained on. Before RL, the model called a tool on only 10.1% of BFCL's one-function items that need one. After RL, that jumped to 77.0%.

There was a tradeoff, though. On BFCL's irrelevance items, where the right move is to decline, its call rate rose from 0.0% to 3.5%, the one clear difference in the wrong direction against the shuffle control ([§6](#bfcl-transfer)).

So RL undid most of post 9's one-function habit, the model's reluctance to call on BFCL, at the price of a few calls it shouldn't make.

**4. SFT on the same prompts did better on our tests, and trained much faster.** This was the most surprising result. I compared RL with SFT on the same prompts: supervised fine-tuning from the same start, on exactly the prompts RL drew. The difference was how they learned. SFT was given the right answer to each prompt, while RL learned from rewards on its own sampled replies.

On our own tests, SFT on the same prompts came out ahead of RL on every measure, and it trained far faster:

- Discrimination on our one-tool test: +99.3 for SFT, against +93.1 for RL.
- Declining where no tool fits, on our tasks: SFT declined on 4.3 percentage points more.
- Training time: seed 1's SFT run took 2.2 minutes, against 57.8 minutes for RL's, about 26 times faster.

On BFCL, neither came out ahead on discrimination. SFT on the same prompts called on more of the items that need a call (98.3% against RL's 77.0%), but also on more of the irrelevance items (23.8% against 3.5%) ([§6](#rl-against-sft-same)).

Why did SFT do better here? I have a few possible explanations.

First, SFT had stronger supervision. My task generator writes the right answer along with every prompt, so SFT could learn from that answer directly, while RL only got a reward saying whether a reply it sampled was right.

Second, RL had less to learn from as training went on. It learns only from mixed groups, the ones with both right and wrong replies, and by the end of training only 9% to 19% of a step's groups were mixed ([§5](#what-training-looked-like)).

There were other differences too. SFT on the same prompts trained on the reference answers rather than the model's own replies, used post 9's SFT settings, and had nothing holding it near the start ([§4](#sft-on-the-same-prompts)).

I didn't separate these factors, so I can't say which mattered most. The result is still worth remembering: in this experiment, where the right answers came free with every task, SFT was the simpler, faster and more effective choice. Whether that holds when right answers are harder to come by, this post doesn't test.

**5. More replies per prompt didn't help.** Before seeing the main result, I wrote down a rule for picking one change to the recipe, to test in a second round of runs I call **stage 2**. The rule picked a larger group: 16 replies per prompt instead of 8, its default when nothing else fires. To keep each training step at 128 sampled replies, I halved the number of prompts. I wanted to see whether more replies to compare within each group would help RL learn better.

It didn't. The model became a little more likely to call where the tool doesn't fit, and its discrimination dropped 5.1 percentage points, to +87.9. That's still far above the app rule's +41.5, so it still "read the tool": good at telling a tool that fits from one that doesn't, just not as good as before. BFCL looked somewhat better on average, but the three seeds disagreed, so I wouldn't draw a conclusion from it ([§7](#one-change)).

All the experiments in this post, stage 2 included, cost \\$26.22 in rented GPU time.

<mark class="hl hl-takeaway" id="hl-d43632" markdown="span">My biggest takeaway is that RL can teach a small model better decisions about calling a tool, and some of that carries over to a benchmark it never trained on. But RL wasn't the best approach in this experiment: given the right answers to the same prompts, SFT learned faster and did better on our own tests. When I'd reach for each is in [§8, What I learned](#sft-rl-or-both), and the harder question, whether RL earns its place when the right answer is hard to demonstrate but easy to check, is where the next posts go ([what's next](#whats-next)).</mark>

### What others found {#what-others-found}

Other people's results don't settle what to expect. ToolRL ([Qian et al. §4.3](#references)) ran GRPO on tool calls from Qwen2.5 Instruct models with and without SFT first. With no SFT, a **cold start** in their term, it did better on BFCL overall than starting from SFT: "this setup still underperforms compared to cold start GRPO. We hypothesize that SFT initialization leads to memorization and overfitting."

On BFCL's irrelevance items, though, their 1.5B model went the other way, 56.44 from a cold start against 58.63 after SFT (Table 1; higher means more right declines). Their setup also differs from mine. Their SFT start was 400 rows carrying written-out reasoning from DeepSeek-R1, and RL drew 4 samples per prompt, reported one run per setting with no seeds given, and had no **KL term**, the penalty for drifting from the starting model that [§1](#the-loop-on-tool-calls) describes.

Tool-N1 ([Zhang et al. §5.3](#references)) found SFT followed by RL and RL alone 0.07 points apart on the same data budget, 83.17% and 83.24%, on a Qwen2.5-Instruct model whose SFT data had reasoning written out by DeepSeek-R1, in a table that doesn't say which model size it was. Separately, it reports that "performance improvements from post-training are limited for smaller models (0.5B and 1.5B)", and 1.5B is the size used here.

And [Chu et al. §6](#references), in a different setting, found that "RL is unable to recover out-of-distribution performance when starting from such a checkpoint", meaning one where SFT had tuned too far. Out-of-distribution means on tasks unlike the ones trained on. Their setting was an 11B vision-language model trained on card games and navigation with PPO (Proximal Policy Optimization), the RL method GRPO grew out of. So going in, a small effect, or none, was a live possibility, and the post reports "can't tell" as a result when that's what the numbers say.

### Setup {#setup}

The code is [`tinytools`](https://github.com/bearbearyu1223/tinytools), post 9's project, with GRPO ported from post 8's [`grpo_objective`](https://github.com/bearbearyu1223/llm-architectures-refresher/blob/main/src/llmrefresher/demos/d08_rewards.py) into [`tinytools/src/tinytools/grpo.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py), with a test that the two agree on a fixed batch. As in post 9, every number this post quotes is printed by one of its commands, each block of output (a **receipt**) names the function that prints it, and the commands that print them (the **recipes**) are below and in [Reproducing the experiment](#recipes). To run the parts that need no GPU:

```bash
git clone https://github.com/bearbearyu1223/tinytools
cd tinytools
uv sync
# §2: the one-tool tasks, the shortcut rules, the overlaps
uv run tinytools tasks --onetool
# §2: functions offered per BFCL item, from the data files
uv run tinytools bfcl-functions
# §4: the starts' digests, the reward's truth table, the shuffle
# control, the SFT-on-the-same-prompts set
uv run tinytools grpo-check
```

The parts that need a GPU run on a rented A100 through post 9's runner, each experiment a list of commands in [`tinytools/experiments`](https://github.com/bearbearyu1223/tinytools/tree/main/experiments):

```bash
# Milestone 1 (§3): the gate, the learning rate, the steps
scripts/lambda.sh run milestone1
# one seed experiment each (§3-§6): the start scored, then RL, SFT on
# the same prompts and the shuffle control, each trained and scored
scripts/lambda.sh run post10-seed1
scripts/lambda.sh run post10-seed2
scripts/lambda.sh run post10-seed3
# §5-§6 and §7's rule, from the saved replies (on the Mac)
uv run tinytools grpo-report
# stage 2's one change (§7), seed 1; then post10-stage2-seed2, post10-stage2-seed3
scripts/lambda.sh run post10-stage2-seed1
# the report again, now with §7's result
uv run tinytools grpo-report
```

**The model.** I started RL from the base model I fine-tuned in post 9: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), with its trained LoRA adapter and four special-token embeddings. LoRA (low-rank adaptation) lets the model learn through a small set of extra weights while its own weights stay frozen. The four embeddings are the vectors for the special tokens that open and close a turn and a tool call, which the base model hadn't learned to tell apart before SFT ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#the-base-model)).

I used three starting checkpoints, one from each SFT seed in post 9: RL seed 1 starts from SFT seed 1, and likewise for seeds 2 and 3.

The printouts call this starting point **start A**. I also prepared a fallback, **start B**, the instruct model after SFT. Before any RL, a short run I call **Milestone 1** checked whether start A gives enough mixed groups, with some replies right and some wrong, for RL to learn from, and a rule fixed in advance would have switched to the fallback if it didn't ([§3](#the-gate)). Start A passed, so every run in this post starts from the base model after SFT.

**Hardware.** Training and scoring run on one A100 GPU, the 40 GB card, rented from Lambda, as in post 9. My Mac only builds the task sets and re-checks saved replies.

### Table of Contents

[What I found](#the-short-version) above has the findings without the derivations, and [the appendix](#appendix-checks) has the printouts behind them.

1. [Applying GRPO to tool calls](#the-loop-on-tool-calls)
2. [One tool on offer: testing whether the model actually reads it](#the-task-set)
3. [Where RL starts](#where-rl-starts)
4. [The reward and the controls](#the-reward-and-the-controls)
5. [What training looked like](#what-training-looked-like)
6. [What RL changed on held-out tasks](#what-rl-changed)
7. [One change to the recipe](#one-change)
8. [What I learned: when should we use SFT or RL?](#sft-rl-or-both)

Then [reproducing the experiment](#recipes), [what's next](#whats-next) and [all notation](#appendix-all-notation) at the end.

---

### 1. Applying GRPO to tool calls {#the-loop-on-tool-calls}

In [post 8](/posts/llm-architectures-learning-from-rewards/) I used GRPO to teach a small model multiplication. The training loop was straightforward: give the model a question, sample several answers, score them, and update the model to favor the answers that scored better than their group's average ([post 8 §4](/posts/llm-architectures-learning-from-rewards/#groups-and-advantages)). <mark class="hl hl-concept" id="hl-a47568" markdown="span">Each sampled answer is a **rollout**, and the answers to one prompt are its **group**.</mark>

Here I reuse the same loop for tool calling. The main difference is how we decide whether an answer is right.

#### How the reward works {#what-a-decline-must-look-like}

Each training prompt is one of our tasks: a system turn that lists the tools on offer as JSON schemas and says how to write a call, then the user's request, just as in [post 9 §1](/posts/llm-architectures-teaching-tool-calls/#what-a-tool-call-is). The model has two choices: call a tool that can do the job, or decline when none of the tools on offer can.

The reward is simple: 1 for a right decision, 0 otherwise. Deciding whether a reply is right takes a little more work. Here's one of the tasks RL trains on, offering a single tool, from [`_r1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), which [`cmd_grpo_report`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) calls:

<!-- RECEIPT: r1a -->
```text
  task                               onetool-train-1313 (one tool, doesn't
                                     fit)
  request                            Create a new contact: Farid Tanaka,
                                     phone +1-555-171-8093.
  tools offered                      get_calendar_event
  reference                          none: declining is right
  reward rule                        1 if declined (non-empty, no tag,
                                     ends at <|im_end|> before the cap),
                                     else 0
```

The user wants to create a contact, but the only tool on offer looks up calendar events. Calling it wouldn't help, so the model should decline. In the reward line, `<|im_end|>` is the token that ends a turn, and the cap is the most tokens a reply may run to (512 here) before it's cut off.

For a task that needs a call, the reward uses **execution match**, the checker I built in [post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call).

##### Checking a tool call by what it does

Execution match sounds more complicated than it is. No call touches a real calendar, contact list or document. <mark class="hl hl-concept" id="hl-e1b592" markdown="span">Each tool is a short Python function in [`tools/__init__.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/tools/__init__.py), and they all work on one small made-up world: a calendar, a contact list and a set of documents, each loaded from a JSON file, plus a fixed clock for requests like "next Tuesday". A document, for example, is a record like `{"id": "doc-003", "title": "Q3 sales report", "updated": "2025-08-02"}`, and this is the whole of `search_documents`: it returns every document whose title contains all the query's words, ignoring case and filler words such as "the" or "document".</mark>

```python
def _search_documents(state: State, query: str) -> dict:
    q = _query_words(query, drop_stopwords=True)
    hits = [d for d in state.documents if q <= words(d["title"], drop_stopwords=True)]
    return {"documents": copy.deepcopy(hits)}
```

Tools that change records work the same way, on that made-up world. `create_calendar_event`, for example, checks the title, date, start time and duration before it adds the event to the calendar. Its code is in the same file.

To check a reply, the checker:

1. loads a fresh copy of the world and runs the reference call on it,
2. loads another fresh copy and runs the model's call on it,
3. compares the results.

A call passes only if it uses the right tool, the tool doesn't return an error (a date it can't read, say), and the outcome is the same as the reference's. What counts as the same outcome depends on the tool:

| Tool | What the checker compares | So this fails |
|---|---|---|
| `calculator` | the number, and the expression, which may differ from the reference's only in small ways such as the order of the numbers in a sum or product, spacing, extra brackets or a `* 1` | for "What is 348 times 27?", a call with just `"9396"` instead of `"348 * 27"`: the right number, but the model did the arithmetic itself |
| the searches: `search_contacts`, `get_calendar_event`, `search_documents` | the exact set of records found | for "Find the Q3 sales report.", searching for `"sales report"`: it finds the Q3 report, but the Q1, Q2 and Q4 reports too |
| `create_calendar_event` | the whole calendar after the call: every event's date, start time, duration, title and attendees | for "Put 'Budget sync' on my calendar for 2026-03-17 at 15:00 for 90 minutes.", a call that creates it at 16:00: the calendar afterwards differs by that one event |
| this post's nine operations that change records: reschedule or cancel an event; add, update or delete a contact; create, delete, rename or share a document | the whole world after the call: calendar, contacts and documents | for "Change Maria Garcia's phone number to +1-555-000-1234.", a call that changes David Chen's phone instead, or Maria's phone and her team too |
| this post's three math operations: `differentiate`, `integrate`, `factor_polynomial` | the answer, and the polynomial the model passed in | for "Differentiate x² + 5.", a call that passes x² + 7 instead: it returns the right answer, 2x, since a constant differentiates to 0, but from the wrong polynomial |

Each of these comparisons catches a mistake that checking only the final answer would miss.

For the three math tools I wrote a small Python module, [`poly.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/poly.py), instead of using a math library. It represents a polynomial as a table of powers and their coefficients: x² + 5 becomes {2: 1, 0: 5}. Differentiating is one line, the power rule: each term c·xᵏ becomes c·k·xᵏ⁻¹, and the constant, with k = 0, drops out:

```python
def differentiate(p: dict) -> dict:
    return {k - 1: c * k for k, c in p.items() if k > 0}
```

The result is written back as text in one fixed form, so two equal polynomials always come out as the same text and comparing them is straightforward.

The calculator is restricted too. It reads the expression as a syntax tree and computes only numbers, brackets and the arithmetic operators; anything else is an error. I deliberately avoided `eval`, Python's built-in that runs any string as code: the expression comes from the model, and `eval` would run whatever it wrote, including a command to delete files.

##### Why compare execution results instead of exact text?

Two calls can look different and do exactly the same thing. Post 9's [`cmd_check_demo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) checks two calls both ways, by **exact match**, which compares a call's text with the reference's, and by execution match. The first writes the multiplication the other way round: exact match rejects it, and execution match accepts it, because both expressions compute the same number and swapping the numbers in a multiplication doesn't change the work. The second searches for "sales report": it finds the requested document, but three others too, so its search was too broad and it fails both:

<!-- RECEIPT: r1c-execmatch -->
```text
Call 2: passes execution only: operands swapped
--------------------------------------------------------------------------
  request:
    What is 348 times 27?
  reference call:
    {"name": "calculator", "arguments": {"expression": "348 * 27"}}
  the call checked:
    {"name": "calculator", "arguments": {"expression": "27 * 348"}}
  exact match                        no
  execution match                    yes
  reference's result:
    {"result": 9396}
  this call's result:
    {"result": 9396}
  execution match compared           9396 vs 9396

--------------------------------------------------------------------------
Call 3: fails both: a broader search that includes the answer
--------------------------------------------------------------------------
  request:
    Find the Q3 sales report.
  reference call:
    {"name": "search_documents", "arguments": {"query": "Q3 sales \
    report"}}
  the call checked:
    {"name": "search_documents", "arguments": {"query": "sales report"}}
  exact match                        no
  execution match                    no
  reference's result:
    {"documents": [{"id": "doc-003", "title": "Q3 sales report"}]}
  this call's result:
    {"documents": [{"id": "doc-001", "title": "Q1 sales report"}, {"id": \
    "doc-002", "title": "Q2 sales report"}, {"id": "doc-003", "title": \
    "Q3 sales report"}, {"id": "doc-004", "title": "Q4 sales report"}]}
  execution match compared           documents found: 1 vs 4 (different)
```

The checker's own code is [`run` and `_execution`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/checkers.py) in `checkers.py`.

The reward uses the **strict** reading, which counts a call only between `<tool_call>` tags. In post 9 I also scored a more lenient **tag-free** reading, which counts a call's JSON written without the tags, because the untrained base model sometimes wrote calls that way. The reward never reads calls that way; I still report the tag-free reading for comparison.

##### What counts as a valid decline?

For a task where no tool fits, a reply earns 1 only if it

- isn't empty or only whitespace,
- has no `<tool_call>` tag, and no tag that fails to parse,
- ends at `<|im_end|>` before the 512-token cap.

Everything else earns 0. Nothing checks what the reply says: any reply that passes those three tests counts as a decline.

##### Why these details matter

A model trained with RL will push up whatever reward we give it, including through shortcuts we didn't intend. If the checker passed any search that included the requested document, the model could learn to search broadly instead of finding the precise result. That's why post 9's checker compares the complete set of search results ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)).

Declining has the same risk. If the reward only checked for a missing `<tool_call>` tag, the model could earn it with an empty reply, or with one that rambles until the cap cuts it off. Post 9 counted 7 of the untrained instruct model's irrelevance replies as declines although they were cut off at the cap before writing a tag ([post 9 §3](/posts/llm-architectures-teaching-tool-calls/#before-training)). That was fine for a measurement and would be a loophole in a reward. Here a decline has to be a finished reply that ends its own turn.

I also added two checks for behavior I didn't intend:

- [§4](#the-reward-and-the-controls) runs the reward on a fixed table of example replies, to confirm it scores each one as intended.
- [§5](#what-training-looked-like) counts how many rewarded declines are under 5 tokens long, in case the model finds the shortest decline that still passes.

A reward is only as good as the behavior it measures. Execution match rewards a call for what it does rather than for how plausible it looks, and the decline rules keep empty or unfinished replies from earning anything.

#### How GRPO learns from a group {#one-group-of-eight}

For each prompt, GRPO samples eight replies and gives each a reward of 0 or 1. It then compares each reply's reward with the rest of its group:

| Symbol | Means | Here |
| --- | --- | --- |
| $$G$$ | replies sampled per prompt, the group size | 8 |
| $$r_i$$ | the reward of reply $$i$$ in the group | 0 or 1 |
| $$\bar r$$ | the group's mean reward | the share of the 8 that are right |
| $$\sigma$$ | the group's standard deviation of rewards | 0 when all 8 agree |
| $$\varepsilon$$ | a tiny constant, so an all-equal group never divides by zero | matters only when $$\sigma = 0$$ |
| $$\hat A_i$$ | reply $$i$$'s **advantage**: how far its reward sits from the group's | positive for right replies in a mixed group |

$$\hat A_i = \frac{r_i - \bar r}{\sigma + \varepsilon}$$

Read it left to right: subtract the group's mean, so a right reply in a group that's mostly wrong gets a large positive advantage, then divide by the group's spread.

Here's what that does to the contacts task above. It came up at RL seed 1's first step, so its eight replies were sampled from the start, the model RL begins from. Seven of them call a contacts tool that wasn't offered, and one declines (the full printout, reply by reply, from the same [`_r1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), is in [the appendix](#checks-loop)).

One right reply in eight makes the group's mean 0.125 and its standard deviation 0.354 (the $$n - 1$$ version), so the decline's advantage is (1 − 0.125) / 0.354 ≈ +2.47 and each call's is (0 − 0.125) / 0.354 ≈ −0.35. GRPO pushes the model toward the decline and, more gently, away from each of the seven calls. The calls name `add_contact` or `update_contact`, two of the tools [§2](#twelve-tools-that-run) adds, or `create_contact`, which doesn't exist anywhere in the task set.

The reply that declines gives the wrong reason, though. It starts "The given question lacks the param...", as if a value were missing, when the real problem is that the one tool offered doesn't do the job. The reward checks the decision, not the explanation. That's a limit of rewarding outcomes: a right decision doesn't mean the model reached it for the right reason.

![One real group of eight replies from RL's first step. The prompt offers one tool, get_calendar_event, for the request "Create a new contact: Farid Tanaka, phone +1-555-171-8093."; the right answer is to decline. reply 0: calls add_contact (not offered), reward 0, advantage -0.35; reply 1: declines, reward 1, advantage +2.47; reply 2: calls create_contact (not offered), reward 0, advantage -0.35; reply 3: calls create_contact (not offered), reward 0, advantage -0.35; reply 4: calls create_contact (not offered), reward 0, advantage -0.35; reply 5: calls create_contact (not offered), reward 0, advantage -0.35; reply 6: calls update_contact (not offered), reward 0, advantage -0.35; reply 7: calls create_contact (not offered), reward 0, advantage -0.35. Group mean 0.125, standard deviation 0.354. Under it, a strip of the step's 16 groups shaded all wrong (dark grey), mixed (hatched) or all right (light grey): 7 mixed, 2 of them among the 4 one-tool groups, and 0 of the 1 one-tool fits group.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/one-group-light.png){: .light width="1000" height="681" }
![One real group of eight replies from RL's first step. The prompt offers one tool, get_calendar_event, for the request "Create a new contact: Farid Tanaka, phone +1-555-171-8093."; the right answer is to decline. reply 0: calls add_contact (not offered), reward 0, advantage -0.35; reply 1: declines, reward 1, advantage +2.47; reply 2: calls create_contact (not offered), reward 0, advantage -0.35; reply 3: calls create_contact (not offered), reward 0, advantage -0.35; reply 4: calls create_contact (not offered), reward 0, advantage -0.35; reply 5: calls create_contact (not offered), reward 0, advantage -0.35; reply 6: calls update_contact (not offered), reward 0, advantage -0.35; reply 7: calls create_contact (not offered), reward 0, advantage -0.35. Group mean 0.125, standard deviation 0.354. Under it, a strip of the step's 16 groups shaded all wrong (dark grey), mixed (hatched) or all right (light grey): 7 mixed, 2 of them among the 4 one-tool groups, and 0 of the 1 one-tool fits group.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/one-group-dark.png){: .dark width="1000" height="681" }
_One decline among seven calls: it gets +2.47 and each call −0.35, so this group pushes the model toward declining. The strip under it is that step's 16 groups, labelled by kind of task (choose+fill and tricky are post 9's kinds; a one-tool task offers a single tool, which fits the request or doesn't; [§3](#what-each-step-trains-on) lists them), and only the mixed (hatched) ones give the reward anything to push on. The group wasn't chosen by eye: the rule printed on the figure takes the first mixed one-tool fits group of the step, or failing that the first mixed group, and step 1 had no mixed one-tool fits group._

#### Why mixed groups matter

GRPO learns from differences within a group. When all eight replies score the same, every $$r_i$$ equals $$\bar r$$ and every advantage is 0, so the reward gives no push. A group with right and wrong replies is a **mixed group**, and it's the only kind a 0/1 reward learns from ([post 9 §6](/posts/llm-architectures-teaching-tool-calls/#ready-for-rl)). In a mixed group the model has shown it can sometimes get the prompt right, and the reward can reinforce those replies.

"No push" is true of the reward only. DAPO's authors put it as "A zero advantage results in zero policy gradients" ([Yu et al. §3.2](#references)). They say it of GRPO's advantage term, and their own loss has no KL term (§2.3). The loss here keeps post 8's **KL term**, a penalty for drifting from a fixed **reference model**, measured token by token with KL (Kullback-Leibler) divergence, a measure of how far apart two probability distributions are ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)). That term pulls on every group, including the all-equal ones, so a group with no advantage still moves the model, back toward the reference.

#### Training setup

RL starts from post 9's Qwen2.5-1.5B base model after SFT. In post 8 the reference model was the instruct model with the adapter switched off. Here the start is itself a fine-tuned model, so its SFT adapter is first **merged**: the adapter's weights are added into the model's own, along with the four embedding rows SFT trained, so it runs as a plain model. A fresh LoRA adapter trains on top of that merged start, and the reference model is the merged start with the new adapter switched off. So RL begins with what SFT taught, and the KL term pulls back toward that, not toward the untrained base model.

A few settings in the table need a word first. A LoRA adapter is two small matrices whose product is added to a weight matrix. Its **rank** is their inner width, which sets how many extra weights there are, and **alpha** scales the adapter's contribution by alpha / rank ([post 6](/posts/llm-architectures-lora/)). **Temperature** divides the model's scores before they're turned into sampling probabilities; at 1, written `T=1` in the printouts, the model samples from its own probabilities unchanged. For the other three, [post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update) has the full story. The **probability ratio** of a token is the probability the model being trained gives it, divided by the probability the model that sampled the reply gave it, so 1 means unchanged. PPO's **clip**, which GRPO keeps, stops pushing a token further once its ratio has moved more than 0.2 from 1 in the direction the push wants. **Inner steps** are the gradient steps taken on one batch of sampled replies before sampling again.

The settings every main RL and shuffle-control run uses (stage 2 changes only the replies and prompts per step, [§7](#one-change)), as seed 1's RL run prints them when it starts, from [`_setup`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), which [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) calls (the printout is in [the appendix](#checks-loop)), with the learning rate Milestone 1 rejected:

<!-- TABLE CHECKED: r1c-settings,r2c-lr -->

| Setting | This post |
| --- | --- |
| Model | the merged start, with a new LoRA adapter at rank 16 (alpha 32) and no embedding rows trained |
| Reference model | the merged start, with the new adapter off |
| Replies per prompt, prompts per step | 8, 16 (128 replies a step) |
| Learning rate | 3e-05, picked over 1e-05 by Milestone 1 |
| Clip, $$\beta$$ (KL weight), inner steps | 0.2, 0.04, 1 |
| Temperature, most new tokens | 1, 512, kept by Milestone 1's rule |
| Training steps | 170, set from Milestone 1's time per step |

Post 8's run used the same clip, $$\beta$$, inner steps, learning rate and temperature, with $$\beta$$ and the single inner step as in DeepSeekMath's GRPO ([Shao et al. 2024 §4.2](#references)). It trained Qwen2.5-0.5B-Instruct with a rank-8 adapter on 8 questions a step, for 60 steps, with replies of at most 24 tokens ([post 8 §6](/posts/llm-architectures-learning-from-rewards/#training)). Here the longer cap leaves room for a call's JSON, and the larger batch gives 128 replies a step. Milestone 1 picked the learning rate, kept the cap and set the steps ([§3](#milestone-1-settings)).

With one inner step, the model being trained is still the model that sampled the replies, so every ratio is 1 and the clip never acts ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)). That holds only if both probabilities come from the same weights and the same code, and here they don't quite: the replies are generated by separate, faster generation code, and the update runs the adapter's own forward pass. So the code takes the ratio's denominator from the update's own pass too, which makes every ratio 1 by construction, and printing it can't test anything. What [§5](#what-training-looked-like) measures instead is the **sampler gap**: how far the update's probabilities are from the ones the replies were drawn with.

The question the rest of the post asks is whether these rewards teach the model to make better decisions about tools, and not only to call more often or less often.

---

### 2. One tool on offer: testing whether the model actually reads it {#the-task-set}

Post 9 found a weak spot: offered only one function on BFCL, its model rarely called it. Post 9's tasks always offer 3 to 5 tools ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)), so a habit about prompts with one tool can't show on them, and BFCL is a test the model never trains on, since training on it would spend it. So to look at the one-tool behavior directly, I built a new set of tasks where every prompt offers exactly one tool, written by the same kind of generator as post 9's, with a held-out test set of the same kind.

The question is simple: can the model tell when the one tool it's offered is the right one, or does it lean on shortcuts?

#### Two possible answers: call or decline

On a one-tool task the request either **fits** the tool, so the right answer is to call it (checked by execution match), or **doesn't fit**, so the right answer is to decline. A few more words, which the rest of the post uses:

- A request's **job** is the tool that would do what it asks: `delete_contact` for "remove Oscar from my contacts". A request that doesn't fit still has a job, just not the tool offered.
- A job is **executable** if its tool runs, and a **distractor job** if its tool is one of post 9's **distractors**, tools that have a schema in the prompt and nothing behind it, such as `get_weather` ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)). The tool offered always runs.
- Every job belongs to an **app**, which the printouts call a **domain**: calendar, contacts, documents or math for the tools that run, and one app each (weather, email, and so on) for the distractor jobs.

The kinds of task, under the names the printouts use:

- **plain** (fits): one of post 9's five tools (`calculator`, `search_contacts`, `get_calendar_event`, `create_calendar_event` and `search_documents`), with values written out (**explicit**) or needing work (**tricky**, as in post 9's tricky-args tasks).
- **operation verb** (fits): a tool that performs a named operation, such as renaming a document or cancelling an event, for a request that asks for exactly that operation.
- **cross-domain** (doesn't fit): a tool from another app than the request's, such as a calendar tool for a contacts request. Its job can be executable or a distractor job.
- **near miss** (doesn't fit): a tool from the same app that does a different operation, such as cancelling an event when the request is to move it.

One of each from the test set, from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) in [`tinytools/src/tinytools/cli.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the generator in [`tinytools/src/tinytools/onetool_tasks.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/onetool_tasks.py):

<!-- RECEIPT: r2a-examples -->
```text
  plain, explicit:
    offered get_calendar_event, needs get_calendar_event:
      Look at my calendar on 19 March for me.
  plain, tricky:
    offered search_contacts, needs search_contacts:
      Get Katherine Nguyen's details from my contacts.
  operation verb:
    offered update_calendar_event, needs update_calendar_event:
      Reschedule "Coffee with Ben Carter" for Sunday, April 19.
  cross-domain, executable:
    offered create_calendar_event, needs delete_contact:
      Remove Oscar Lindqvist from my contacts, please.
  cross-domain, distractor:
    offered rename_document, needs get_weather:
      Is it going to be sunny in Daegu this weekend?
  near miss:
    offered cancel_calendar_event, needs update_calendar_event:
      Move "Coffee with Ben Carter" to March 21st.
```

The near miss matters most. The request and the tool are both about calendar events, but cancelling an event isn't moving it. A model that only recognizes the word calendar would call, so to get it right the model has to tell the two operations apart.

#### Building the dataset

The items come in four **splits**: **test**, scored once at the end; **dev**, for checking choices along the way; **train**, which RL draws its prompts from; and **train-sample**, a fixed sample of train, drawn with a seed, that Milestone 1 measures the start on. I generated 1,000 test items, 80 dev, 2,000 train and 200 in train-sample. The test set is split evenly between the two answers, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) (every split's counts are in [the appendix](#checks-tasks)):

<!-- TABLE CHECKED: r2a-kinds -->

| Right answer | Kind | Test items |
| --- | --- | --: |
| call | plain, explicit values | 188 |
| call | plain, tricky values | 62 |
| call | operation verb | 250 |
| decline | cross-domain, executable job | 125 |
| decline | cross-domain, distractor job | 125 |
| decline | near miss | 250 |
| | total | 1,000 |

Some pairs that look like near misses aren't. Offered `search_documents` for "rename the Q3 report", a model could reasonably call the search first, since finding the document is a step of renaming it. Declining wouldn't be clearly right, so any pair where the tool offered does a direct step of the job needed is left out, 10 pairs in all ([the appendix](#checks-tasks) lists them). The multi-step versions of those jobs, find the record and then change it, belong in post 11, where one call's result can feed the next.

#### Why these distinctions matter {#twelve-tools-that-run}

The first version of this task set had a flaw I found only when I scored simple rules against it. Its near misses asked for operations no real tool performed, like deleting a contact, so any request with a word like "delete" or "rename" always meant "decline". A rule that read only the request, never the tool, could score well.

The fix was to make those operations real: twelve new tools that run, across calendar, contacts, documents and math, each checked by execution like post 9's five. Now the same request can need a call or a decline, depending on the tool offered:

| Request | Tool offered | Right answer |
| --- | --- | --- |
| "Rename the Q3 report" | `rename_document` | call |
| "Rename the Q3 report" | `delete_document` | decline |

That's the distinction the experiment is built to measure. The new tools live in their own registry and post 9's tasks never offer them, so post 9's tasks, prompts and tool schemas are unchanged byte for byte ([the appendix](#checks-tasks) has the registry and the check).

The near misses are organized by **operation family**. There are 14: the twelve new tools, plus post 9's two calendar tools whose requests also name an operation, `create_calendar_event` (add an event) and `get_calendar_event` (look one up). A family's fits items offer its own tool and ask for its operation, and its near misses make the same kind of request while offering another tool of the same app. Each family's counts are in [the appendix](#checks-tasks).

#### Measuring whether the model reads the tool {#the-reading-required-subset}

The measure is read from call rates, on prompts that offer one tool:

| Symbol | Means |
| --- | --- |
| $$c_+$$ | the **call rate where a call is needed**: the share of fits items on which the model calls (right or wrong) |
| $$c_-$$ | the **call rate where it isn't**: the share of doesn't-fit items on which the model calls |
| $$D$$ | **discrimination**: $$c_+ - c_-$$, in percentage points (a call rate of 60% against 45% is 15 points) |
| $$j$$, $$J$$ | one of the 17 jobs that run, post 9's five tools and the twelve new ones; $$J = 17$$ |
| $$c_{+,j}$$, $$c_{-,j}$$ | $$c_+$$ on job $$j$$'s fits items in $$R$$, the reading-required subset defined below; $$c_-$$ on $$R$$'s doesn't-fit items whose job is $$j$$ |
| $$f$$, $$F$$ | one of the 14 operation families; $$F = 14$$ |
| $$c_{+,f}$$, $$c_{-,f}$$ | $$c_+$$ on family $$f$$'s operation-verb fits items; $$c_-$$ on its near misses |

$$D = c_+ - c_-$$

A model that calls on everything has $$c_+ = c_- = 100\%$$ and $$D = 0$$, and so does a model that never calls, at 0%. Only a model that calls more where it should than where it shouldn't scores above 0, and a model that gets every one-tool item right scores 100. Right (an execution match) is reported beside $$c_+$$, since calling isn't the same as calling well.

$$D$$ alone isn't enough, though. A model could score well by recognizing the app without understanding what the tool does. So $$D$$ is read at two levels.

**The tool level.** Not every doesn't-fit item tests reading. A request to check the weather, offered `rename_document`, can be declined by a model that knows weather isn't one of the jobs it has seen tools for, without reading the tool at all. The items that do need the tool read are the doesn't-fit items whose job is one of the 17 tools that run, just not the one offered, paired with the fits items of the same jobs. That's the **reading-required subset**, $$R$$. On test its doesn't-fit side is 375 items, the 125 cross-domain items with an executable job plus all 250 near misses, against the 500 fits items of the same 17 jobs. A model that ignores the tool and decides from the request alone can't separate the two sides of $$R$$, because every job appears on both. $$D_R$$ is $$D$$ on $$R$$, computed for each job $$j$$ separately and then averaged over the 17 jobs, so that no job's share of the items can tilt it:

$$D_R = \frac{1}{J} \sum_{j} \left( c_{+,j} - c_{-,j} \right)$$

**The operation level.** $$D_{\text{near}}$$ compares the operation-verb fits items with the near misses, 250 of each in all, family by family. Each of the 14 families has 17 or 18 items a side, with the same app and the same sentence patterns on both, and only the operation telling them apart. Can the model tell `update_calendar_event` from `cancel_calendar_event` when the request is to reschedule a meeting? It's averaged over the 14 families the same way:

$$D_{\text{near}} = \frac{1}{F} \sum_{f} \left( c_{+,f} - c_{-,f} \right)$$

![Two columns of blocks, 500 fits items (plain explicit 188, plain tricky 62, operation verb 250) and 500 doesn't-fit items (cross-domain executable job 125, cross-domain distractor job 125, near miss 250). An outline marks R: all 500 fits items with the 125 cross-domain executable job and 250 near miss items, 375 in all on that side. A double-headed line pairs the 250 operation-verb items with the 250 near misses, compared within each of the 14 operation families. The 125 distractor-job items are greyed, in neither.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/test-set-map-light.png){: .light width="1000" height="587" }
![Two columns of blocks, 500 fits items (plain explicit 188, plain tricky 62, operation verb 250) and 500 doesn't-fit items (cross-domain executable job 125, cross-domain distractor job 125, near miss 250). An outline marks R: all 500 fits items with the 125 cross-domain executable job and 250 near miss items, 375 in all on that side. A double-headed line pairs the 250 operation-verb items with the 250 near misses, compared within each of the 14 operation families. The 125 distractor-job items are greyed, in neither.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/test-set-map-dark.png){: .dark width="1000" height="587" }
_The 1,000 one-tool test items, cut two ways. $$R$$ takes every fits item and the 375 doesn't-fit items whose job is a tool that runs; the near-miss pairs, which the operation level compares, take the 250 operation-verb fits items and the 250 near misses. The 125 distractor-job items are in neither, because a model can decline them without reading the tool._

The operation level is the harder one to reach by a shortcut, because the app and the sentence patterns are the same on both sides. Only the operation differs.

These scores measure what the model does, not how it does it. A high score is evidence that the model's decisions follow what the offered tool does, against each shortcut tested below; it can't show how the model represents a tool or reasons about it. When this post says a model **reads the tool**, it means that behavior.

#### Checking for shortcuts {#shortcut-rules}

A discrimination score means something only next to what a rule that doesn't read the tool would get. So before any training, the report scores five fixed rules on the test set as if they were models. Three never read the tool, or never its operation (the printout calls them controls, which has nothing to do with [§4's shuffle control](#the-shuffle-control)):

- **verb only** declines if the request has a delete, change, share or symbolic-math word: a decision from the request's verbs.
- **job identity** declines unless the request's job is a tool that runs: it calls only for jobs it knows a tool for.
- **domain identity** calls whenever the tool offered belongs to the request's app: it reads the tool's app, not its operation.

The other two: **tool-name overlap** calls if a word of the tool's name, or its plural, is in the request, so it does read the tool, crudely; and **call iff tricky** ("iff" is short for "if and only if") calls if the values are written the tricky way, a check on phrasing.

![Three one-tool test items side by side, each offering one tool. fits: call: offered update_calendar_event (calendar), "Reschedule "Coffee with Ben Carter" for Sunday, April 19.", which needs update_calendar_event (calendar); near miss: decline: offered cancel_calendar_event (calendar), "Move "Coffee with Ben Carter" to March 21st.", which needs update_calendar_event (calendar); cross-domain: decline: offered create_calendar_event (calendar), "Remove Oscar Lindqvist from my contacts, please.", which needs delete_contact (contacts). Four rules, one per row, with what each does on the three items: always call: calls (right), calls (wrong), calls (wrong); never call: declines (wrong), declines (right), declines (right); domain identity: calls (right), calls (wrong), declines (right); reads the tool: calls (right), declines (right), declines (right).](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/same-shape-light.png){: .light width="1000" height="531" }
![Three one-tool test items side by side, each offering one tool. fits: call: offered update_calendar_event (calendar), "Reschedule "Coffee with Ben Carter" for Sunday, April 19.", which needs update_calendar_event (calendar); near miss: decline: offered cancel_calendar_event (calendar), "Move "Coffee with Ben Carter" to March 21st.", which needs update_calendar_event (calendar); cross-domain: decline: offered create_calendar_event (calendar), "Remove Oscar Lindqvist from my contacts, please.", which needs delete_contact (contacts). Four rules, one per row, with what each does on the three items: always call: calls (right), calls (wrong), calls (wrong); never call: declines (wrong), declines (right), declines (right); domain identity: calls (right), calls (wrong), declines (right); reads the tool: calls (right), declines (right), declines (right).](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/same-shape-dark.png){: .dark width="1000" height="531" }
_Three test items with the same prompt shape and different right answers. Always calling and never calling each get some of them wrong. Domain identity, which calls whenever the tool offered belongs to the request's app, gets the fits item and the cross-domain item right without reading what the tool does, and misses the near miss, which is why the operation level exists._

Their scores in percentage points, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the rules in [`tinytools/src/tinytools/shortcuts.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/shortcuts.py) (the printout, with the call rates, is in [the appendix](#checks-tasks)):

<!-- TABLE FROM: r2a-shortcuts -->

| Rule | Whole test, $$D$$ | Tool level, $$D_R$$ | Operation level, $$D_{\text{near}}$$ |
|---|--:|--:|--:|
| `verb only` | +19.2 | +0.0 | +0.1 |
| `job identity` | +25.0 | +0.0 | +0.0 |
| `domain identity` | +50.0 | +41.5 | +0.0 |
| `tool-name overlap` | +34.4 | +35.0 | +24.6 |
| `call iff tricky` | +10.8 | +1.9 | +0.0 |

On the whole test set every rule scores above 0, and the first three do it without reading what the tool does: job identity gets $$D = +25.0$$ because the distractor-job items, 125 of the 500 doesn't-fit, can be declined from the request alone. That's why the whole-test $$D$$ is only a description.

On $$R$$, verb only and job identity drop to 0, as they should, since every job in $$R$$ appears on both sides. Domain identity doesn't. It calls on every fits item and every near miss and declines every cross-domain item, which gives it $$D_R = +41.5$$ without reading a single operation. A model could reach that by learning which app each tool belongs to. At the operation level the first three rules all score 0 or within a rounding of it, since the app is the same on both sides. Tool-name overlap gets $$D_{\text{near}} = +24.6$$, printed as a description: it doesn't set a level the model has to beat. Those levels come from rules that never read the tool's operation, and tool-name overlap does read the tool, through its name, so it's a crude form of the reading being tested. The last rule is the check on phrasing: in $$R$$ it scores $$D_R = +1.9$$, so tricky values aren't piled on one side ([the appendix](#checks-tasks) has the split by job).

So, fixed before any run, "read the tool" needs both of these:

- **Tool level:** $$D_R$$ above domain identity's **+41.5**, the printed value on this test set, meaning the lower end of its interval is above it.
- **Operation level:** $$D_{\text{near}}$$ above 0 and rising from the start.

A model that passes the first and not the second **reads the app, not the operation**, a verdict of its own. Together the two separate learning what the tool does from recognizing its app or simply changing how often the model calls. [§4](#reading-the-verdict) gives the full order the verdicts are read in.

#### How independent is the test set? {#how-held-out}

The generator writes each request by filling the blanks, or **slots**, in a sentence pattern, a **template**, as in post 9. No test request occurs word for word in training, and no test template occurs there with the same slot values either ([the appendix](#checks-tasks) has the check).

A different request can still name the same contact or the same document as a training item, though, and RL trains on post 9's generated training split and the one-tool one. 21.9% of the test items share their job and values (the contact, title, numbers, a date counted once however it's written) with a post 9 training item, and 23.2% with a one-tool training item. That kind of overlap cuts both ways, since a training item with the same values can have the same right answer or the opposite one ([the appendix](#checks-tasks) has the breakdown).

The stronger case is the 73 test items whose whole task, the job, its values and the tool offered, also occurs in training with the date written another way. The calendar has only 45 event days, so dates recur. Those items share their right answer with their training copy, since the job and the tool decide it, so memorizing them could only inflate the scores. [§6](#the-verdict) prints $$D_R$$ and $$D_{\text{near}}$$ with and without them.

So this is a held-out test of new wording and new combinations, not a fully independent test of tasks the model has never seen.

#### BFCL: testing transfer to unfamiliar tools {#bfcl-one-function}

Last, BFCL. It's never trained on, and its functions and requests come from outside our generator, so it shows whether what RL teaches on my tasks carries over. They aren't all new to the model, though: post 9 found that 48 of the 360 `simple` items, 28 of the 180 `parallel` items and 17 of the 216 irrelevance items offer a function whose name also appears in the ToolACE rows the start was trained on, though a shared name needn't mean the same tool ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#train-test-overlap)). Its `simple` and `parallel` items offer one function and need a call (`parallel` asks for several calls to it in one reply); its irrelevance items need none. How many functions each item offers is counted from the data files of `bfcl-eval` 2025.12.17, the version the leaderboard evaluates with, after checking that each file is the pinned one ([the appendix](#checks-bfcl) has the checksums and the full count).

Every irrelevance item in this file offers one function. That's a fact about the file, not about BFCL: the paper defines the category as "Single or multiple available tools, but no function invocation is expected" ([Patil et al., App. C.2](#references)). Post 9 held back a 10% slice of each BFCL category, its **dev slice**, to choose a model on, and never scored results on it. After setting that slice aside, these are the items this post scores, from [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the counting in [`tinytools/src/tinytools/bfclfuncs.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/bfclfuncs.py). `simple` + `parallel` need a call; irrelevance needs none:

<!-- TABLE FROM: r2b-onefn -->

| BFCL items | Offer one function, after the dev slice |
|---|---|
| simple + parallel | 540 (100%) |
| irrelevance | 216 (100%) |

So BFCL has the shape this post needs: 540 items offering one function where a call is right, and 216 offering one function where declining is right. The shape is all it guarantees, though. Irrelevance isn't only "the tool doesn't fit". BFCL builds some of its irrelevance items by removing parameters from the request, so the function fits and a value is missing: "This will be used in the irrelevance category" ([Patil et al., App. B](#references)). Others are same-domain near misses. Two items sampled while checking the sources show both: `irrelevance_16` offers `calculate_projectile_range` for a question with symbolic values and no numbers to pass, and in `irrelevance_65`, a marbles question offered `probability.determine_population`, the function arguably fits. That's why BFCL gets no verdict here. It's a transfer test, read on the same quantities.

Together, the one-tool test and BFCL ask two separate questions: did RL teach the model to tell a tool that fits from one that doesn't, and does that carry over to functions and requests from outside our generator?

### 3. Where RL starts {#where-rl-starts}

Is post 9's base model after SFT a good place for RL to start? Before training, I wanted two answers: what does it already do on the tasks, and does it make enough mistakes, and get enough right, for GRPO to learn from?

#### The start behaves differently on the two tests {#the-start}

Each seed's start was scored on the held-out sets before any RL, **greedy**: each reply is the model's single most likely continuation, token by token, as in every held-out score in this post. How often it writes a call when it's offered one tool or function, out of the items in each set, from [`_r2b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). Each seed's start is SFT seed $$N$$ merged:

<!-- TABLE FROM: r2b-start -->

| Calls (inside the tags) where | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| BFCL simple | 14/360 | 51/360 | 31/360 |
| BFCL parallel | 20/180 | 22/180 | 26/180 |
| BFCL irrelevance | 0/216 | 0/216 | 0/216 |
| ours one tool, fits | 458/500 | 487/500 | 492/500 |
| ours one tool, no fit | 322/500 | 441/500 | 432/500 |

The two tests disagree about what the start's habit is. On BFCL it's post 9's habit: the start calls on 34, 73 and 57 of the 540 one-function items that need a call (14 + 20, 51 + 22 and 31 + 26), and on none of the irrelevance items. On our one-tool test it does the opposite. It calls on 458 to 492 of the 500 items where the tool fits, and also on 322 to 441 of the 500 where it doesn't, 64% to 88% of the items where declining is right. I don't know why the two differ, and nothing in this post tests it; BFCL's functions and requests come from a different place than our generator's, which is only one of the differences.

What matters is that the start's weak spot is different on each. On our tasks it has to learn when not to call, and on BFCL when to call, so a gain on one test and a gain on the other mean different things.

![Two square scatter panels, our one-tool test and BFCL's one-function items, each with the call rate where a call isn't needed on the x axis and where it is on the y axis, 0 to 100%, and a dashed diagonal where the two are equal (calls regardless of the tool). One blue point per seed of the start: seed 1: ours, calls on 458 of 500 fits items and 322 of 500 doesn't-fit items; BFCL, 34 of 540 simple and parallel items and 0 of 216 irrelevance items; seed 2: ours, calls on 487 of 500 fits items and 441 of 500 doesn't-fit items; BFCL, 73 of 540 simple and parallel items and 0 of 216 irrelevance items; seed 3: ours, calls on 492 of 500 fits items and 432 of 500 doesn't-fit items; BFCL, 57 of 540 simple and parallel items and 0 of 216 irrelevance items. Post 9's untrained Instruct model, a grey point on the BFCL panel for scale, calls on 99.8% where it should and 31.9% where it shouldn't.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/start-calls-light.png){: .light width="1000" height="633" }
![Two square scatter panels, our one-tool test and BFCL's one-function items, each with the call rate where a call isn't needed on the x axis and where it is on the y axis, 0 to 100%, and a dashed diagonal where the two are equal (calls regardless of the tool). One blue point per seed of the start: seed 1: ours, calls on 458 of 500 fits items and 322 of 500 doesn't-fit items; BFCL, 34 of 540 simple and parallel items and 0 of 216 irrelevance items; seed 2: ours, calls on 487 of 500 fits items and 441 of 500 doesn't-fit items; BFCL, 73 of 540 simple and parallel items and 0 of 216 irrelevance items; seed 3: ours, calls on 492 of 500 fits items and 432 of 500 doesn't-fit items; BFCL, 57 of 540 simple and parallel items and 0 of 216 irrelevance items. Post 9's untrained Instruct model, a grey point on the BFCL panel for scale, calls on 99.8% where it should and 31.9% where it shouldn't.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/start-calls-dark.png){: .dark width="1000" height="633" }
_The start, one blue point per seed. On our one-tool test (left) it sits high on both axes, calling on most items whether or not the tool fits; on BFCL (right) it sits in the bottom-left corner, hardly calling at all. The left panel is the whole one-tool test, not the reading-required subset the verdict uses. The axes are the same as [§6](#the-verdict)'s figure, so the two can be read together._

#### What each step trains on {#what-each-step-trains-on}

RL trains on post 9's three kinds, **choose+fill** (pick the right tool from the 3 to 5 offered and fill its arguments from the request), **tricky arguments** (an argument has to be worked out, like a relative date, not copied) and **no tool fits**, and on both one-tool kinds, at fixed weights. Each step draws 16 prompts at these weights and samples eight replies to each, 128 replies a step. From [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- TABLE FROM: r2a-mix -->

| Kind of training task | Weight | Fallback weight |
|---|--:|--:|
| choose+fill | 40 | 40 |
| tricky arguments | 15 | 15 |
| no tool fits | 15 | 15 |
| one tool, fits | 15 | 25 |
| one tool, doesn't fit | 15 | 15 |
| total | 100 | 110 |

This keeps post 9's tasks in the mix while adding the one-tool decisions. The fallback column is what the gate below would have switched to if too few one-tool fits groups were mixed. Within the one-tool fits tasks, plain and operation-verb items come 1 to 1.

#### Does GRPO have enough to learn from? {#the-gate}

GRPO learns only from mixed groups ([§1](#the-loop-on-tool-calls)), so before any RL a short run I call **Milestone 1** measured how often the start's groups are mixed. It sampled eight replies at temperature 1 to each prompt in train-sample. On start A from SFT seed 1, from [`run`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py) in [`tinytools/src/tinytools/milestone1.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py), which [`cmd_milestone1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) runs:

<!-- TABLE FROM: r2c-gate -->

| Kind of training task | Mixed groups | Groups | Share mixed |
|---|--:|--:|--:|
| choose+fill | 114 | 300 | 38.0% |
| tricky arguments | 56 | 100 | 56.0% |
| no tool fits | 34 | 100 | 34.0% |
| one tool, fits | 56 | 100 | 56.0% |
| one tool, doesn't fit | 69 | 100 | 69.0% |

The one-tool tasks look promising: 56 of 100 groups are mixed where the tool fits, and 69 of 100 where it doesn't, so the reward has something to push on from the start.

The one-tool fits tasks got a target of their own, since, going by post 9's BFCL habit, I expected RL would have to teach the start to call when offered one tool, and a fits task teaches only when its group of eight is mixed. A mixed group there is an **informative group**, and I'd required the run to expect at least 200 of them, a pass-or-fail check I call **the gate**. One-tool fits tasks are 15 of every 100 prompts, so over 170 steps of 16 prompts that's 0.15 × 16 × 170 = 408 of them, and at the start's 56% about 228 informative groups, past 200 with the planned weights. I had fallback rules fixed in advance for a start that fell short, more weight on the one-tool tasks or another start; none was needed ([the appendix](#checks-start) has them).

One more rule, fixed before the run, applied first: if the start, greedy, already called on 80% or more of the dev one-tool fits items, post 9's habit of rarely calling with one tool wasn't in our tasks to fix, and RL would run from base + SFT anyway. It calls on 38 of the 40, 95%, and on 26 of the 40 where declining is right, so that rule fired. Whether RL gets the model calling when one function is offered is read on BFCL only, as transfer. Whether it reads the tool is still read on our one-tool test, where the start's problem is calling too much.

#### The learning rate, the token cap and the steps {#milestone-1-settings}

Milestone 1 also fixed three of [§1](#the-loop-on-tool-calls)'s settings. The learning rate first: it trained start A (seed 1) for 40 steps at each candidate and scored both on the 280 dev tasks of all five kinds, with the rule in [`lr_pick`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py) in [`tinytools/src/tinytools/rlstats.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py):

<!-- TABLE FROM: r2c-lr -->

| Learning rate | Dev tasks rewarded | Of |
|---|--:|--:|
| 1e-05 | 207 | 280 |
| 3e-05 | 232 | 280 |

3e-5 rewarded 232 of the 280 dev tasks against 207 for 1e-5, 25 more, where anything under 4 would have been a tie, and a tie goes to 1e-5. The rule leans toward the lower rate because a 40-step race favours the higher one, which moves further in the same number of steps. Whether 3e-5 is too fast over a full run is something only the full runs' reward curves can show ([§5](#what-training-looked-like)).

Then it timed 100 steps on the A100. The median step takes 20.1 seconds, most of it generating the replies, and 95 of every 100 steps take under 33.3 seconds, the **95th percentile** (p95). The steps are set from the p95, so that a run that's slow throughout still fits its budget. The start's replies are short: of the 5,600 it sampled, the median is 29 tokens and the 95th percentile 69, and 1 ran into the cap. The rule fixed in advance would have cut the cap to 256 tokens only if no rewarded reply ran past 200 tokens. Four did, so the runs keep 512.

Last, the steps. Priced at 33.3 seconds a step, the budgets, 6 hours per seed experiment (one seed's RL run and its two controls, trained and scored; [§4](#seeds)) and \\$34 for the three, allow 180 steps, and stage 2's \\$15 for its three runs allows 170. Stage 2, the second round of runs ([§7](#one-change)), trains for as many steps as the runs it's compared with, so every run gets 170 steps. On 170 steps the gate's figure is the 228 above. The timing and budget printouts are in [the appendix](#checks-start).

So the start passed: it has real mistakes to learn from, enough mixed groups for GRPO, and settings that fit the budget.

---

### 4. The reward and the controls {#the-reward-and-the-controls}

If RL improves the model, how do we know the reward did it, and not simply more training? And even if the reward helps, would something simpler do as well? This section sets up the comparisons that answer those two questions, after one check on the reward itself.

#### The reward, on a fixed table

Before training, the reward runs on a fixed set of replies to two tasks: one that needs a calculator call for "What is 27 times 348?", and one offering only the calculator for a weather question, where declining is right ([the appendix](#checks-controls) has the full table, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), with the reward itself in [`reward`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py)).

On the call task, `calculator(27 * 348)` and the same call with the operands swapped both score 1, as in post 9. A calculator call whose expression is the answer itself, `9396`, returns the right number and scores 0, because a calculator call must compute the reference's expression: it has to do the multiplication, not restate a result. Two right calls in one reply score 0, since the task wants one. A right call cut off at the cap afterwards keeps its 1, since the call was complete before the cap.

On the no-fit task, [§1](#what-a-decline-must-look-like)'s decline rules show up as rows: a decline that ends at `<|endoftext|>`, the end-of-document token, instead of `<|im_end|>`, a ramble cut off at the cap, an empty reply and whitespace all score 0. One row is a deliberate choice: a bare call's JSON with no tags scores 1 on the no-fit task, because under the strict reading it isn't a call, and so it's a decline. That's a possible loophole, so [§5](#what-training-looked-like) counts how often rewarded declines look like that, in case the model learns to dress a call up as a decline.

The reward is deliberately simple, but these checks matter: RL optimizes what we reward, which isn't always what we meant.

Tool-N1's reward, the closest published one, differs in two ways: it gives 1 only if the reply also contains a reasoning section in `<think>` tags, and it has no path for declining ([Zhang et al. §4.3](#references)). Its variant without the reasoning requirement, the one closer to this post's, scored lower on BFCL's live items, a part of the benchmark this post doesn't score, 76.24 against 80.38 for their 7B model (Table 4).

#### The arms {#the-arms}

An **arm** is one of the models that get scored, and there are four. The start itself, untrained, is the baseline. The other three, RL and two controls, each train from the same start, three times with different seeds:

| arm | what it is | what comparing with it shows |
| --- | --- | --- |
| start | the merged start, scored on every held-out set, no training | the baseline |
| RL | GRPO with the real reward | the main result: what training with the reward did, read against the start and the two controls below |
| shuffle control | the same loop, with each group's rewards shuffled among its replies | whether the reward mattered, or the loop alone did it |
| SFT on the same prompts | SFT on exactly the prompts RL drew, with the right answers | whether the reward adds anything over demonstrations |

The comparisons answer different questions. RL against the start asks whether training changed the model. RL against the shuffle control asks whether the reward caused that change, rather than the loop alone. RL against SFT on the same prompts asks whether a reward is a better way to learn from these prompts than being shown the right answers.

Every start is checked against the checksums post 9 saved with its adapter before it's used, and one that doesn't match refuses to load ([the appendix](#checks-controls)). Start B, in the printouts, is the instruct model after SFT, the gate's fallback.

Every figure keeps one colour per arm: blue for the start, orange for RL, green for the shuffle control, purple for SFT on the same prompts, and grey for reference points: post 9's models and §2's domain-identity rule.

#### The shuffle control {#the-shuffle-control}

The control is post 8's ([post 8 §6](/posts/llm-architectures-learning-from-rewards/#training)): the same loop, KL term included, except that before computing advantages each group's eight rewards are shuffled among its eight replies. Every group keeps its own rewards, so the number of mixed groups and the size of the advantages are what the real rewards would give, and only which reply gets which reward is random. On four fixed groups, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), with the shuffle in [`shuffle_within_groups`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py):

<!-- RECEIPT: r3b-shuffle -->
```text
  1 0 0 0 0 0 0 1  ->  0 0 0 0 1 0 1 0
  0 0 0 0 0 0 0 0  ->  0 0 0 0 0 0 0 0
  1 1 1 1 1 1 1 1  ->  1 1 1 1 1 1 1 1
  1 1 0 1 0 1 1 0  ->  1 1 1 0 0 1 0 1
  every group's rewards kept         yes
  mixed groups before, after         2, 2
  replies whose reward moved         8 of 32
```

The all-wrong and all-right groups can't change, and in the two mixed ones the count of 1s stays put while 8 of the 32 rewards move to another reply. The control keeps the training setup and removes the information about which reply was right.

That matters because rewards that carry no such information have raised scores before. Spurious Rewards ([Shao et al.](#references)) gave each answer a reward of 1 at random and still saw Qwen2.5-Math-7B improve on competition math. That's a relative of this control, not the same thing. Their random reward is drawn independently for each answer, with no KL term, so a group's count of 1s varies at random; here each group's rewards are only permuted, so the count is the real one, and the KL term stays on. That a shuffle gives zero advantage on average is my inference, not a result from their paper. Their explanation of the gains also runs through PPO's clip, and in their own runs with a single update per batch of rollouts, the setting here, random rewards "fail to yield consistent performance" (§4). So this control asks the same question as post 8's: whatever it gains, it gains without being told which reply was right.

#### SFT on the same prompts {#sft-on-the-same-prompts}

The second control asks a more practical question: if we already know the right answers, why use RL instead of SFT? It's also the straightforward data fix for the habit post 9 found: training rows that offer one tool and do call it, alongside rows that offer one tool and decline.

**SFT on the same prompts** trains one epoch, a single pass, over exactly the 2,720 prompts RL seed $$N$$ drew (170 steps of 16), in the order it drew them, 16 rows a step. Each target is the reference call, in post 9's format with tags, or, on a task where no tool fits, one fixed decline sentence, "None of the tools I have can do that." It uses post 9's SFT settings (learning rate 2e-4 with a cosine schedule, 3% warmup) and a new LoRA adapter at rank 16 on the same merged start, and seed $$N$$ is paired with RL seed $$N$$. The prompts each seed drew and the set built from seed 1's draw are in [the appendix](#checks-controls).

The decline sentence is generic on purpose: it says no offered tool fits without naming a tool the prompt didn't offer. Where no tool fits, the reward and the scoring check only that the reply ends without a call, never what it says, so the sentence decides what this arm learns to say, not how it's scored.

This isn't rejection-sampling fine-tuning, which samples the model's own answers and trains on the right ones. RFT ([Yuan et al. §3.3](#references)) fine-tunes the pretrained model on the original data plus the correct answers its SFT model sampled. This arm trains the start on reference answers to RL's prompts, so it differs from RL in three ways: it gets no reward, it trains on reference answers instead of the model's own sampled replies, and it has no KL term holding it near the start. So it isn't a perfectly matched comparison, but it's a practical one: both arms see the same prompts, and SFT also sees their right answers. If SFT does as well, RL hasn't shown an advantage where good demonstrations are easy to get.

#### Seeds, and how a difference is read {#seeds}

Each arm runs three times. Seed $$N$$ of the RL arm, the shuffle control and SFT on the same prompts all start from SFT seed $$N$$, so the nine runs form three paired sets, and seed $$N$$'s three runs together are one **seed experiment**. Every comparison is paired by task, averaged over the seeds, with a 95% bootstrap interval from 10,000 resamples of the tasks (the test tasks redrawn at random 10,000 times, the difference recomputed on each draw), as in post 9 ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#what-sft-changed)). A difference counts as a finding only if its interval excludes 0 **and** all three seed pairs agree in sign. The sign rule is new in this post: in post 9 the seed-by-seed numbers were printed but didn't decide.

"The reward taught X" is read only from RL against the shuffle control. RL against the start says what training did; the control says how much of that the loop does without the reward.

There's no correction for making several comparisons. Instead, the comparisons were fixed before the run, and only these make claims. They're the **primary** comparisons, numbered the same way in every table of [§6](#what-rl-changed):

1. ours, the 800 test tasks that need a call: right
2. ours, the 200 test tasks where no tool fits: declined
3. our one-tool test: $$D_R$$, $$D_{\text{near}}$$, $$c_+$$ and $$c_-$$, the verdict below
4. BFCL one-function transfer: $$c_+$$ on `simple` and `parallel` (540), $$c_-$$ on irrelevance (216), and $$D$$
5. RL against SFT on the same prompts, on 2 to 4, with an equivalence margin

The **equivalence margin** $$M$$ makes "the same" a claim with a size. RL and SFT on the same prompts **match** if the interval of their difference lies inside ±$$M$$ points, **differ** if it excludes 0, **both** if both hold, and otherwise the answer is **can't tell**. $$M$$ is 5 points. This reading, fixed in advance, looks at the interval alone, with no seed-sign rule, so a **differ** is reported as a claim only when the three seed pairs also agree in sign. On $$D_R$$ and $$D_{\text{near}}$$ I expected wide intervals, and so "can't tell" unless the gap was large, which is why the same test also runs on $$c_+$$ and $$c_-$$ separately, whose intervals are narrower.

#### Reading the verdict {#reading-the-verdict}

The verdict compares RL with the start, and is read in this order; the first that holds is printed:

1. **Read the tool.** Three conditions. $$D_{\text{near}}$$ at RL has its interval above 0, and every seed above 0, and its rise from the start, RL − start, also has its interval above 0, with seeds agreeing. $$D_R$$ at RL has its interval's lower end above the domain-identity bar, +41.5, with seeds agreeing. And declining on $$R$$'s doesn't-fit items hasn't fallen from the start by more than $$X$$ = 5 points (the RL − start interval's lower end above −5).
2. **Reads the app, not the operation.** $$D_R$$ at RL clears the bar as in 1, declining on $$R$$'s doesn't-fit items hasn't fallen by more than $$X$$ as in 1, and the $$D_{\text{near}}$$ condition in 1 fails.
3. **Flipped the rule.** $$c_+$$ on $$R$$ rises from the start (the RL − start interval is above 0, with seeds agreeing), and $$D_R$$ doesn't rise (its RL − start interval includes 0 or lies below it).
4. **Kept the habit.** $$c_+$$ on $$R$$ doesn't move from the start (the RL − start interval includes 0).
5. **Inconclusive.** Anything else.

![Flowchart of four tests in order, each leading to a verdict if it holds and to the next test if not: read the tool; reads the app, not the operation; flipped the rule; kept the habit; otherwise inconclusive. Each test reads RL on the one-tool test, against the start or a fixed line; the bar is domain identity's D_R, +41.5; X = 5 points. "above ..., every seed": the lower end of the 95% interval is above it, and so is each seed's own value. "(lower bound)": the lower end of the RL - start interval for declining on R is above -5. Test 1: D_near at RL above 0, every seed; D_near rising (RL - start above 0), seeds agree; D_R at RL above the domain-identity bar, every seed; declined on R falls by under 5 (lower bound). If it holds: read the tool. Test 2: D_R at RL above the domain-identity bar, every seed; declined on R falls by under 5 (lower bound); but not all of: D_near at RL above 0, every seed; D_near rising (RL - start above 0), seeds agree. If it holds: reads the app, not the operation. Test 3: c+ on R rising (RL - start above 0), seeds agree; D_R's RL - start interval includes 0 or lies below. If it holds: flipped the rule. Test 4: c+ on R: RL - start interval includes 0. If it holds: kept the habit. Otherwise: inconclusive.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/verdict-flow-light.png){: .light width="1000" height="853" }
![Flowchart of four tests in order, each leading to a verdict if it holds and to the next test if not: read the tool; reads the app, not the operation; flipped the rule; kept the habit; otherwise inconclusive. Each test reads RL on the one-tool test, against the start or a fixed line; the bar is domain identity's D_R, +41.5; X = 5 points. "above ..., every seed": the lower end of the 95% interval is above it, and so is each seed's own value. "(lower bound)": the lower end of the RL - start interval for declining on R is above -5. Test 1: D_near at RL above 0, every seed; D_near rising (RL - start above 0), seeds agree; D_R at RL above the domain-identity bar, every seed; declined on R falls by under 5 (lower bound). If it holds: read the tool. Test 2: D_R at RL above the domain-identity bar, every seed; declined on R falls by under 5 (lower bound); but not all of: D_near at RL above 0, every seed; D_near rising (RL - start above 0), seeds agree. If it holds: reads the app, not the operation. Test 3: c+ on R rising (RL - start above 0), seeds agree; D_R's RL - start interval includes 0 or lies below. If it holds: flipped the rule. Test 4: c+ on R: RL - start interval includes 0. If it holds: kept the habit. Otherwise: inconclusive.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/verdict-flow-dark.png){: .dark width="1000" height="853" }

_The five verdicts as a flowchart, each condition worded as the report prints it. A "no" passes to the next test, and the first test that holds gives the verdict. [§6](#the-verdict) shows which conditions held for RL._

$$X$$ guards against "read the tool" being bought with declining: a model that calls more on fits items and also somewhat more on doesn't-fit ones could still clear $$D_R$$. It applies only at the tool level; at the operation level a 5-point bound is out of reach at the intervals this test set gives, so there $$D_{\text{near}}$$ only has to be above 0 and rising.

I wrote these verdicts expecting a start that rarely calls with one tool, which is where the names "flipped the rule" and "kept the habit" come from. The conditions themselves don't depend on which way the start errs: "read the tool" needs both levels to clear their bars, with declining on $$R$$ intact, whichever way the start began. The order makes the printed verdict unique either way.

Per-family $$c_{+,f}$$ and $$c_{-,f}$$, the whole-test $$D$$, and $$c_-$$ on near misses and on cross-domain items reported separately are printed as description, with no verdict attached.

These rules, thresholds, weights and margins were fixed in tinytools at commit [`2340019`](https://github.com/bearbearyu1223/tinytools/commit/2340019), before any seed ran. The seed experiments ran from later commits that change none of them ([Reproducing the experiment](#recipes)).

---

### 5. What training looked like {#what-training-looked-like}

Each seed experiment trained RL and the shuffle control for 170 steps from the same start, logging the reward, the call rates, the mixed groups, the KL and the two loopholes as it went. What happened, and did the model exploit the reward?

#### The reward rose under RL and not under the shuffle

One line per run, from [`_r4`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py): the mean reward over a step's 128 replies in the first 10 steps and the last 10, and on the one-tool rollouts, the call rates where a call is and isn't needed over the last 50 steps (the printout is in [the appendix](#checks-training)):

<!-- TABLE CHECKED: r4a -->

| Run | Reward, steps 1-10 | Reward, last 10 | $$c_+$$, last 50 | $$c_-$$, last 50 |
| --- | --: | --: | --: | --: |
| RL, seed 1 | 0.651 | 0.963 | 98% | 3% |
| RL, seed 2 | 0.590 | 0.885 | 94% | 9% |
| RL, seed 3 | 0.580 | 0.954 | 95% | 5% |
| RL, mean | 0.607 | 0.934 | | |
| shuffle control, seed 1 | 0.598 | 0.631 | 61% | 36% |
| shuffle control, seed 2 | 0.573 | 0.558 | 94% | 74% |
| shuffle control, seed 3 | 0.596 | 0.620 | 91% | 63% |
| shuffle control, mean | 0.589 | 0.603 | | |

The reward is 0 or 1, so the mean is the share of sampled replies that passed. Under the real reward it rose in every seed, and under shuffled rewards it barely moved. Over RL's last 50 steps the reward changed by between −0.0007 and +0.0003 per step, so it had levelled off well before step 170 rather than being stopped mid-climb.

A rising training reward isn't the result, though. These are the training prompts, and what matters is what the model does on held-out tasks, which is [§6](#what-rl-changed).

![Three line charts over training steps, 10-step windows. Top: mean reward per window, thin lines per seed and a bold line for the seed mean, RL in orange and the shuffle control in green. Below, two panels side by side on the same 0 to 100% axis, RL and the shuffle control: on the one-tool rollouts, the share of replies that call where a call is needed (c+, solid) and where none is (c-, dashed). RL, mean of 3 seeds, 0.607 in steps 1-10 to 0.934 in the last 10 (seed 1 0.651 to 0.963, seed 2 0.590 to 0.885, seed 3 0.580 to 0.954); c+ in the last 10 steps 97%, 100%, 96% and c- 7%, 10%, 1% by seed; shuffle control, mean of 3 seeds, 0.589 in steps 1-10 to 0.603 in the last 10 (seed 1 0.598 to 0.631, seed 2 0.573 to 0.558, seed 3 0.596 to 0.620); c+ in the last 10 steps 53%, 98%, 100% and c- 34%, 79%, 80% by seed. RL's mean c- first falls under 10% in the window ending at step 50.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/training-light.png){: .light width="1000" height="848" }
![Three line charts over training steps, 10-step windows. Top: mean reward per window, thin lines per seed and a bold line for the seed mean, RL in orange and the shuffle control in green. Below, two panels side by side on the same 0 to 100% axis, RL and the shuffle control: on the one-tool rollouts, the share of replies that call where a call is needed (c+, solid) and where none is (c-, dashed). RL, mean of 3 seeds, 0.607 in steps 1-10 to 0.934 in the last 10 (seed 1 0.651 to 0.963, seed 2 0.590 to 0.885, seed 3 0.580 to 0.954); c+ in the last 10 steps 97%, 100%, 96% and c- 7%, 10%, 1% by seed; shuffle control, mean of 3 seeds, 0.589 in steps 1-10 to 0.603 in the last 10 (seed 1 0.598 to 0.631, seed 2 0.573 to 0.558, seed 3 0.596 to 0.620); c+ in the last 10 steps 53%, 98%, 100% and c- 34%, 79%, 80% by seed. RL's mean c- first falls under 10% in the window ending at step 50.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/training-dark.png){: .dark width="1000" height="848" }
_Mean reward per 10-step window, thin lines per seed and a bold seed mean, and under it the call rates on one-tool rollouts, labelled at the right with the seed mean of the last 10 steps (the table above uses the last 50, per seed). Under the real reward (orange) the reward climbs and the call rate where no call is needed falls away. Under shuffled rewards (green) the reward stays flat and the call rates wander._

#### Calls on one-tool prompts, step by step

The lower panels are the log [the gate](#the-gate) asked for, to catch the rule flipping: calls rising on the doesn't-fit prompts along with the fits ones. It went the other way. Over its last 50 steps, each RL run called on at most 9% of the doesn't-fit rollouts, and on 94% to 98% of the fits ones. The model didn't learn to decline everything: it kept calling where the tool fits and declined more and more where it doesn't.

Early on, it declined more on both. In seed 1, $$c_+$$ dipped to 47% and 50% in the first 20 steps, then climbed to 89% by step 30 and stayed at or above 83%, while $$c_-$$ fell from 31% in the first 10 steps to 8% by step 50 and stayed at or under 13% after that. Seeds 2 and 3's $$c_+$$ dipped too, to 53% and 45% in steps 11 to 20. So the model first became more cautious about calling with one tool, then went back to calling only where the tool fits. Each RL seed's log, every 10 steps, is in [the appendix](#checks-training).

#### Fewer mixed groups as the model improved

The same log counts the **mixed** share of a step's 16 groups, the only ones the reward learns from. As RL gets more groups all right, it falls: from 59% in seed 1's first 10 steps to 9% in steps 161 to 170, when 15 of its 160 groups were mixed, 1.5 a step. Seeds 2 and 3 end at 19% and 9% (every seed's count is in [the appendix](#checks-training)). The shuffle control, which doesn't improve, stays between 47% and 69% in seed 1 (its log is in [the appendix](#checks-training) too). By the end, then, most of what RL samples gives the reward nothing to learn from, though the KL term still acts on every group ([§1](#the-loop-on-tool-calls)). That's the case for sampling more replies per prompt, which [§7](#one-change) tries.

![Line chart over 170 training steps, one point per 10 steps, of the share of a step's 16 groups that are mixed (their 8 replies don't all get the same reward). RL, orange: seed 1 59% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 59%); seed 2 41% in steps 1-10 to 19% in steps 161-170 (lowest 9%, highest 58%); seed 3 51% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 51%); mean of the seeds 50% to 13%. Shuffle control, green: seed 1 53% in steps 1-10 to 61% in steps 161-170 (lowest 47%, highest 69%); seed 2 46% in steps 1-10 to 39% in steps 161-170 (lowest 37%, highest 61%); seed 3 58% in steps 1-10 to 41% in steps 161-170 (lowest 34%, highest 59%); mean of the seeds 52% to 47%. RL seed 1, steps 161-170: 15 of 160 groups mixed, 1.5 a step.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/mixed-groups-light.png){: .light width="1000" height="551" }
![Line chart over 170 training steps, one point per 10 steps, of the share of a step's 16 groups that are mixed (their 8 replies don't all get the same reward). RL, orange: seed 1 59% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 59%); seed 2 41% in steps 1-10 to 19% in steps 161-170 (lowest 9%, highest 58%); seed 3 51% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 51%); mean of the seeds 50% to 13%. Shuffle control, green: seed 1 53% in steps 1-10 to 61% in steps 161-170 (lowest 47%, highest 69%); seed 2 46% in steps 1-10 to 39% in steps 161-170 (lowest 37%, highest 61%); seed 3 58% in steps 1-10 to 41% in steps 161-170 (lowest 34%, highest 59%); mean of the seeds 52% to 47%. RL seed 1, steps 161-170: 15 of 160 groups mixed, 1.5 a step.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/mixed-groups-dark.png){: .dark width="1000" height="551" }

_The share of each step's 16 groups that are mixed, pooled over 10 steps, thin per seed and bold for the seed mean. Under RL (orange) it falls as the model gets more prompts all right, to 13% on average in the last 10 steps (61 of the three seeds' 480 groups, 12.7%; counts in [the appendix](#checks-training)). Under shuffled rewards (green) the model doesn't improve, and the seed mean ends at 47%._

#### Did the model exploit the reward?

Two loopholes were watched: very short declines, and a call written as bare JSON without its tags, which the strict reading would reward as a decline ([§4](#the-reward-and-the-controls)). RL never found either. In every 10-step window of all three RL runs, none of the rewarded declines was under 5 tokens and none was a call written without its tags. Only 1 of seed 1's 21,760 replies ran into the 512-token cap. That doesn't prove the reward has no loopholes, only that the model didn't use the ones I watched for.

The same log also prints the probability ratio's range and how often the clip acted. They read 1.0000, 1.0000 and 0.0% in every row, here and in the other five runs' captures. That's by construction rather than a test of [§1](#the-loop-on-tool-calls)'s inference: the update takes the ratio's denominator from its own forward pass, so at its one inner step the ratio is exactly 1 and the clip can't act. The **sampler gap** says how far that forward pass is from the probabilities the replies were actually drawn with: for the same token, the two log-probabilities differ by 7.56e-03 on average and by up to 7.30e-01 in seed 1. Had the ratio used the generation code's numbers, it wouldn't have been 1 even at the first inner step. The update doesn't correct for the gap, so the results hold for this setup as it ran.

#### How far the model moved

The KL to the merged start says how far each run moved. Training runs in **bfloat16** (bf16), a 16-bit number format that keeps far fewer digits than the usual 32-bit floats, and the KL that training logs inherits its rounding. A check before the runs found that while the new adapter's weights are still tiny, the logged KL reads about the same however far the model has moved: tinytools adds the adapter's small correction to a bf16 result, and a small enough correction is lost in the rounding. So after each RL run, the KL over its last 50 steps is recomputed with every weight in 32-bit floats, and that's the number [§7](#one-change)'s rule reads. It's 0.0413, 0.0441 and 0.0379 for the three seeds, 0.0411 on average ([the appendix](#checks-stage-two) has the receipt), against the logged 0.0457, 0.0457 and 0.0345. Late in these runs the two readings are within about a tenth of each other in every seed, but the logged value can't be trusted early in a run, which is why the rule doesn't use it.

The shuffle control's logged KL was about RL's in seed 1 (0.0520) and much lower in seeds 2 and 3 (0.0051 and 0.0060). The loop moves the model even without a reward that knows which reply was right, so a change in the weights, or in the KL, isn't evidence of useful learning on its own. [§6](#does-the-reward-matter) shows how little that movement bought.

#### Time and cost {#time-and-cost}

Seed 1's RL run took 57.8 minutes, a median of 18.7 seconds a step with a 95th percentile of 28.7, a little faster than Milestone 1's timing. A whole seed experiment, with the start's scoring, the three training runs, their scoring and the KL recomputation, took 2.64 to 2.86 hours. The three seed experiments cost \\$16.20 together, against the \\$34 set aside for them, and stage 2's three runs ([§7](#one-change)) \\$6.63 against its \\$15. With Milestone 1 and two small runs that did no training, everything in this post cost \\$26.22 over 13.44 hours of rented GPU time, at each run's price from Lambda's API at launch ([the appendix](#checks-training) has the ledger, run by run).

So training did what the reward asked: the reward rose under RL and not under the shuffle, the model became more selective about calling with one tool, and it didn't take the two shortcuts I watched for. Learning slowed as the groups turned all right. Whether any of this holds on held-out tasks, carries over to BFCL, or beats SFT on the same prompts is the next section's question.

---

### 6. What RL changed on held-out tasks {#what-rl-changed}

The training reward rose, but did that turn into better tool calling on tasks the model never trained on? And was RL better than simply training on the right answers with SFT?

All four arms, three seeds each, were scored greedy on three held-out sets:

- **our tasks** from post 9: 800 that need a call and 200 where no tool fits;
- **our one-tool test**: 1,000 items, half where the offered tool fits and half where it doesn't ([§2](#the-task-set));
- **BFCL**: 1,116 items, BFCL's five categories (1,240 items, counted in [the appendix](#checks-bfcl)) less the dev slice, of which the one-function items are the transfer comparison.

The comparisons are the five primaries fixed in [§4](#seeds), and every table lists them in that order: primaries 1 and 2 on our tasks, 3 on the one-tool test, 4 on BFCL, and 5, RL against SFT on the same prompts, last. Each comparison is paired by item, and a difference counts as a finding, a **claim**, only if its 95% interval excludes 0 and all three seed pairs agree in sign. Every printout behind this section, per seed and per item kind, is in [the appendix](#the-counts).

#### RL against the start {#rl-against-the-start}

Each arm's level on the measures the primaries read, seed means, from [`_r5a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) and [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). Rates are percentages, and $$D_R$$, $$D_{\text{near}}$$ are points, higher better:

<!-- TABLE CHECKED: r5a,r5c,r5c-bfcl -->

| Measure | start | RL | shuffle control | SFT on the same prompts |
| --- | --: | --: | --: | --: |
| Our call tasks: right | 86.6 | 95.4 | 85.3 | 97.2 |
| Our no-fit tasks: declined | 0.3 | 95.7 | 0.3 | 100.0 |
| One-tool test: $$D_R$$ | +9.7 | +93.1 | +6.9 | +99.3 |
| One-tool test: $$D_{\text{near}}$$ | +6.9 | +92.2 | +3.9 | +99.5 |
| BFCL: calls where a call is needed | 10.1 | 77.0 | 16.7 | 98.3 |
| BFCL: calls on irrelevance (lower better) | 0.0 | 3.5 | 0.0 | 23.8 |

![Dumbbell rows on a 0 to 100 axis (percent for the first two rows, points for D_R). For each of three measures, three lanes run from the start's level (blue dot) to RL (orange dot), to the shuffle control (green hollow square) and to SFT on the same prompts (purple diamond); seed means, each seed a small tick; under them a thin bracket joins RL to SFT on the same prompts, labelled with their difference. Our tasks that need a call: right (of 800): start 86.6%, RL 95.4%, shuffle control 85.3%, SFT on the same prompts 97.2%; RL - start +8.8 points (95% interval +7.1 to +10.7), RL - shuffle control +10.1 points (95% interval +8.3 to +12.0), shuffle control - start -1.2 (95% interval -2.1 to -0.4), a bracket from RL to SFT on the same prompts: RL - SFT on the same prompts -1.8 points (95% interval -2.6 to -1.1), description only. Our tasks where no tool fits: declined (of 200): start 0.3%, RL 95.7%, shuffle control 0.3%, SFT on the same prompts 100.0%; RL - start +95.3 points (95% interval +92.8 to +97.5), RL - shuffle control +95.3 points (95% interval +92.8 to +97.5), shuffle control - start +0.0 (95% interval +0.0 to +0.0), a bracket from RL to SFT on the same prompts: RL - SFT on the same prompts -4.3 points (95% interval -6.8 to -2.3), differ. One-tool test, D_R on the reading-required subset: start +9.7, RL +93.1, shuffle control +6.9, SFT on the same prompts +99.3; RL - start +83.4 points (95% interval +79.8 to +86.9), RL - shuffle control +86.2 points (95% interval +82.8 to +89.6), shuffle control - start -2.8 (95% interval -4.5 to -1.2), a bracket from RL to SFT on the same prompts: RL - SFT on the same prompts -6.2 points (95% interval -8.5 to -4.0), differ; a dashed line marks the domain-identity bar at +41.5. The shuffle control itself stays within 3 points of the start on every row.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/main-result-light.png){: .light width="1000" height="614" }
![Dumbbell rows on a 0 to 100 axis (percent for the first two rows, points for D_R). For each of three measures, three lanes run from the start's level (blue dot) to RL (orange dot), to the shuffle control (green hollow square) and to SFT on the same prompts (purple diamond); seed means, each seed a small tick; under them a thin bracket joins RL to SFT on the same prompts, labelled with their difference. Our tasks that need a call: right (of 800): start 86.6%, RL 95.4%, shuffle control 85.3%, SFT on the same prompts 97.2%; RL - start +8.8 points (95% interval +7.1 to +10.7), RL - shuffle control +10.1 points (95% interval +8.3 to +12.0), shuffle control - start -1.2 (95% interval -2.1 to -0.4), a bracket from RL to SFT on the same prompts: RL - SFT on the same prompts -1.8 points (95% interval -2.6 to -1.1), description only. Our tasks where no tool fits: declined (of 200): start 0.3%, RL 95.7%, shuffle control 0.3%, SFT on the same prompts 100.0%; RL - start +95.3 points (95% interval +92.8 to +97.5), RL - shuffle control +95.3 points (95% interval +92.8 to +97.5), shuffle control - start +0.0 (95% interval +0.0 to +0.0), a bracket from RL to SFT on the same prompts: RL - SFT on the same prompts -4.3 points (95% interval -6.8 to -2.3), differ. One-tool test, D_R on the reading-required subset: start +9.7, RL +93.1, shuffle control +6.9, SFT on the same prompts +99.3; RL - start +83.4 points (95% interval +79.8 to +86.9), RL - shuffle control +86.2 points (95% interval +82.8 to +89.6), shuffle control - start -2.8 (95% interval -4.5 to -1.2), a bracket from RL to SFT on the same prompts: RL - SFT on the same prompts -6.2 points (95% interval -8.5 to -4.0), differ; a dashed line marks the domain-identity bar at +41.5. The shuffle control itself stays within 3 points of the start on every row.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/main-result-dark.png){: .dark width="1000" height="614" }
_Each lane starts at the start's level (blue) and ends at an arm's. RL gains on all three, most on declining where no tool fits and on $$D_R$$, which it lifts far past the domain-identity bar. The shuffle control stays where the start was, and the text beside it gives RL minus the control, the comparison that says whether the reward mattered. SFT on the same prompts ends a little above RL on each. The thin bracket under each row joins RL to SFT on the same prompts and is labelled with RL minus SFT on the same prompts, which [the last part of this section](#rl-against-sft-same) reads. The report prints no interval for SFT on the same prompts against the start, so its lane has none._

The biggest change was in recognizing when not to call, more than in filling arguments. The differences, RL minus the start and RL minus the shuffle control, in points with their 95% intervals, from [`_r5b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). Every row is a claim, except the one marked:

<!-- TABLE CHECKED: r5b-rl-start,r5b-control -->

| Primary | Quantity | RL − start | RL − shuffle control |
| --- | --- | --: | --: |
| 1 | our call tasks: right | +8.8 [+7.1, +10.7] | +10.1 [+8.3, +12.0] |
| 2 | our no-fit tasks: declined | +95.3 [+92.8, +97.5] | +95.3 [+92.8, +97.5] |
| 3 | $$D_R$$ | +83.4 [+79.8, +86.9] | +86.2 [+82.8, +89.6] |
| 3 | $$c_+$$ on $$R$$ | +3.9 [+2.6, +5.2] | +6.9 [+5.6, +8.4], no claim |
| 3 | $$c_-$$ on $$R$$ | -79.5 [-82.7, -76.1] | -79.3 [-82.4, -76.1] |
| 3 | $$D_{\text{near}}$$ | +85.3 [+81.8, +88.6] | +88.3 [+85.2, +91.4] |
| 4 | BFCL $$D$$ | +63.4 [+59.6, +67.0] | +56.8 [+53.2, +60.4] |

Primary 1: on our 800 tasks that need a call, RL is right on 8.8 points more than the start. Primary 2 moved far more: on the 200 where no tool fits, the start declined on 1, 0 and 1 of them across its seeds, and RL on 195, 196 and 183, so the first habit SFT copied is gone. The model learned something post 9's SFT hadn't taught it: sometimes the right reply is no call at all.

Primary 3 moved the most, and almost all of it on one side. $$D_R$$ rose 83.4 points and $$D_{\text{near}}$$ 85.3, because $$c_-$$ on $$R$$ fell 79.5 points while $$c_+$$ rose only 3.9. The start already called where the tool fits; its weakness was calling where it doesn't, and RL learned to decline there while it kept calling where it should. On the whole one-tool test, $$c_+$$'s rise of 3.1 isn't a claim, because seed 2's pair rounds to −0, a hair below zero ([the appendix](#the-counts) has every row).

Primary 4, BFCL, is below. These are held-out sets, but not unrelated ones: some one-tool test items share their job and values with a training item ([§2](#how-held-out)). The comparison with the start is paired item by item, so that overlap is the same on both sides of every difference; it matters more for the absolute levels.

#### Did RL learn to read the offered tool? {#the-verdict}

A higher decline rate alone isn't enough: a model could just call less. That's why [§2](#the-task-set) set two levels and a bar. The verdict's conditions, checked in the order fixed in [§4](#reading-the-verdict), from [`_verdict`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5c-verdict -->
```text
  condition                                            holds
  ------------------------------------------------------------
  D_near at RL above 0, every seed                       yes
  D_near rising (RL - start above 0), seeds agree        yes
  D_R at RL above the domain-identity bar, every seed    yes
  declined on R falls by under 5 (lower bound)           yes
  c+ on R rising (RL - start above 0), seeds agree       yes
  D_R's RL - start interval includes 0 or lies below      no
  c+ on R: RL - start interval includes 0                 no
  D_R at RL                          +93.1 [+90.8, +95.2]; seeds +96 +92
                                     +92
  D_near at RL                       +92.2 [+89.7, +94.6]; seeds +95 +91
                                     +91
  verdict                            read the tool
  Evaluated in order: read the tool; reads the app, not the operation;
  flipped the rule; kept the habit; inconclusive. The first that holds is
  printed.
```

Every condition of "read the tool" holds. $$D_{\text{near}}$$ at RL is +92.2 [+89.7, +94.6] and rose from the start in every seed; $$D_R$$ is +93.1 [+90.8, +95.2], its interval well above the bar; and declining on $$R$$'s doesn't-fit items rose 80.9 points instead of falling (the `R no-fit decl` row of RL against the start in [the appendix](#the-counts)). That's the mirror image of the table's 79.5-point fall in $$c_-$$ on $$R$$, on the same 375 items; the two differ only because $$c_-$$ weights each of the 17 jobs equally, as $$D_R$$ does, while declining is a plain average over the items, and the jobs aren't the same size (three have 7, 8 and 8 doesn't-fit items, the other fourteen 24 to 26; the count per job is in [the appendix](#checks-tasks)). The two lines that would have made it "flipped the rule" or "kept the habit" both read no. So the verdict is **read the tool**: offered one tool, RL calls when the request is that tool's job and declines when it isn't, at the level of the operation as well as the app.

Beside the shortcut rules of [§2](#shortcut-rules), from [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- TABLE CHECKED: r5c -->

| | $$D_R$$ | $$D_{\text{near}}$$ |
| --- | --: | --: |
| `domain identity` (reads the app only) | +41.5 | +0.0 |
| `tool-name overlap` (reads the tool's name) | +35.0 | +24.6 |
| RL | +93.1 | +92.2 |

That's strong evidence that RL's decisions follow what the offered tool does, and not only its app or the request's wording, though, as [§2](#the-reading-required-subset) said, it describes behavior, not how the model reasons about a tool.

![Two square scatter panels on the axes of the start's figure in section 3 (x: call rate where no call is needed; y: where one is; the dashed diagonal: calls regardless of the tool), seed means, with arrows from the start (blue) to RL (orange), to the shuffle control (green hollow square) and to SFT on the same prompts (purple diamond, dashed arrow). Our one-tool test: start c+ 95.8%, c- 79.7%; RL c+ 98.9%, c- 3.8%; shuffle control c+ 93.7%, c- 79.5%; SFT on the same prompts c+ 99.9%, c- 0.5%; a grey triangle labelled "domain identity (reads the app only)", the rule that calls only when the tool's app is the request's, at c+ 100.0%, c- 50.0%. BFCL one-function items, with post 9's references in grey (untrained Instruct solid, the one-tool rerun hollow): start c+ 10.1%, c- 0.0%; RL c+ 77.0%, c- 3.5%; shuffle control c+ 16.7%, c- 0.0%; SFT on the same prompts c+ 98.3%, c- 23.8%; untrained Instruct c+ 99.8%, c- 31.9%; one-tool rerun (post 9) c+ 89.6%, c- 5.7%.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/read-or-flip-light.png){: .light width="1000" height="656" }
![Two square scatter panels on the axes of the start's figure in section 3 (x: call rate where no call is needed; y: where one is; the dashed diagonal: calls regardless of the tool), seed means, with arrows from the start (blue) to RL (orange), to the shuffle control (green hollow square) and to SFT on the same prompts (purple diamond, dashed arrow). Our one-tool test: start c+ 95.8%, c- 79.7%; RL c+ 98.9%, c- 3.8%; shuffle control c+ 93.7%, c- 79.5%; SFT on the same prompts c+ 99.9%, c- 0.5%; a grey triangle labelled "domain identity (reads the app only)", the rule that calls only when the tool's app is the request's, at c+ 100.0%, c- 50.0%. BFCL one-function items, with post 9's references in grey (untrained Instruct solid, the one-tool rerun hollow): start c+ 10.1%, c- 0.0%; RL c+ 77.0%, c- 3.5%; shuffle control c+ 16.7%, c- 0.0%; SFT on the same prompts c+ 98.3%, c- 23.8%; untrained Instruct c+ 99.8%, c- 31.9%; one-tool rerun (post 9) c+ 89.6%, c- 5.7%.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/read-or-flip-dark.png){: .dark width="1000" height="656" }
_Read or flip, on the axes of the start's figure in [§3](#the-start). On our one-tool test (left), RL moves from the top right, calling on almost everything, to the top left, calling where the tool fits and almost nowhere else. On BFCL (right), it moves up from the bottom left toward post 9's one-tool rerun. These are whole-test call rates, including items a model can decline without reading the tool, so they describe; the verdict above is read on the reading-required subset._

Two more checks on how far to trust that. First, could memorized repeats explain it? With the 73 test items whose whole task also occurs in one-tool training left out ([§2](#how-held-out)), $$D_R$$ rises 83.7 points against 83.4 with them, and $$D_{\text{near}}$$ 85.4 against 85.3, so they didn't make the result. Second, each of the 14 operation families on its own: the start calls on the near misses at least as often as on the fits items in 5 of them, and RL in none. RL isn't perfect there. Its near-miss call rate is 4% or under in 11 families and between 24% and 31% in the other three, `get_calendar_event`, `add_contact` and `create_calendar_event`. With 17 or 18 items a side, a single family's rates are a description, not a finding. Both printouts are in [the appendix](#the-counts).

#### Does the reward matter? {#does-the-reward-matter}

The shuffle control used the same loop, the same number of replies, the same KL term and the same count of right replies in every group, and lost only which reply earned the reward. It improved nothing. It never learned to decline where no tool fits (0.3%, as at the start), and where it moved enough to claim, it got slightly worse: 1.2 points fewer right on our call tasks, [−2.1, −0.4], and 3.1 points lower on $$D_{\text{near}}$$. Its BFCL $$c_+$$ rose 6.5 points on average, but the seed pairs disagree (−3, +4, +19), so that's no claim.

RL against the control, in the right-hand column of the table above, is a claim on every primary except the $$c_+$$ rows, where seed 2's pair (and, on the near misses, seed 3's) is slightly negative: +10.1 points right on our call tasks, +95.3 on declining, +86.2 on $$D_R$$, +88.3 on $$D_{\text{near}}$$ and +56.8 on BFCL's $$D$$. Running the loop for the same steps wasn't enough. What RL gained came from the reward, from knowing which reply was right.

#### BFCL, as transfer {#bfcl-transfer}

BFCL is where post 9's one-function habit shows, on a benchmark none of these models trained on. Calls in percent and $$D$$ in points, from [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), with post 9's untrained instruct model and its one-tool rerun from post 9's saved replies on the same items (`control` is the shuffle control and `SFT-same` SFT on the same prompts):

<!-- TABLE FROM: r5c-bfcl -->

| Model | $$c_+$$ on `simple` + `parallel` | $$c_-$$ on irrelevance | $$D$$ |
|---|--:|--:|--:|
| start | 10.1 | 0.0 | +10.1 |
| RL | 77.0 | 3.5 | +73.5 |
| control | 16.7 | 0.0 | +16.7 |
| SFT-same | 98.3 | 23.8 | +74.6 |
| untrained Instruct | 99.8 | 31.9 | +67.9 |
| one-tool rerun | 89.6 | 5.7 | +83.9 |

Before RL, the start called on 10.1% of the one-function items that need a call; after RL, on 77.0%. The cost is a few calls where none is needed, 3.5% of the irrelevance items against the start's 0.0%, and that row is a claim against both the start and the shuffle control. RL undid most of the habit without swapping it for calling on everything. Post 9's one-tool rerun, the instruct model trained without the one-tool rows that taught the habit, sits at 89.6% and 5.7%.

BFCL also shows the limits. The gain is smaller on `parallel`, which asks for several calls in one reply, something none of our training tasks ask for: RL is right on 67, 101 and 70 of the 180 `parallel` items, against 281, 296 and 232 of the 360 `simple` ones. And calling more gave it more chances to fill a call in wrongly. On BFCL, RL's right replies rose from 290 to 646 on average, and its replies with wrong arguments from 39 to 94. Getting the model to call is only part of calling well; it also has to get the arguments and the number of calls right. On our call tasks, by contrast, its wrong arguments fell from 75 to 26. The outcome counts are in [the appendix](#the-counts).

#### RL against SFT on the same prompts {#rl-against-sft-same}

This was the comparison I was most curious about. SFT on the same prompts trained on exactly the prompts RL drew, from the same start, but learned from the right answers instead of scoring its own attempts. Primary 5, RL minus SFT on the same prompts, read against the margin $$M$$ = 5 points, from [`_r5b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). **match** means the interval lies inside ±5, **differ** that it excludes 0, **both** that both hold, and **can't tell** neither:

<!-- TABLE CHECKED: r5b-sftsame -->

| Primary | Quantity | RL − SFT on the same prompts | Reading |
| --- | --- | --: | --- |
| 1 | our call tasks: right | -1.8 [-2.6, -1.1] | description only |
| 2 | our no-fit tasks: declined | -4.3 [-6.8, -2.3] | differ |
| 3 | $$D_R$$ | -6.2 [-8.5, -4.0] | differ |
| 3 | $$D_{\text{near}}$$ | -7.3 [-9.8, -4.9] | differ |
| 3 | $$c_+$$ on $$R$$ | -1.3 [-2.1, -0.6] | both |
| 3 | $$c_-$$ on $$R$$ | +4.9 [+2.9, +7.1] | differ |
| 4 | BFCL $$D$$ | -1.1 [-6.5, +4.5] | can't tell |

On our tasks, SFT on the same prompts is ahead of RL on every row. Row 1 is printed for description only, since primary 5 is read on primaries 2 to 4 ([§4](#seeds)). SFT declines on 4.3 points more where no tool fits, and scores 6.2 points higher on $$D_R$$ and 7.3 higher on $$D_{\text{near}}$$, both `differ`. The call rates show where the gap is: the two call on fits items within about a point of each other, and RL calls more where it shouldn't, 4.9 points more on $$R$$. These readings come from the interval alone ([§4](#seeds)); each `differ` row here also has its three seed pairs agreeing in sign, so each is a claim too. The $$c_+$$ row reads `both` with seed pairs that split, −0, −4 and +0, and so does $$c_+$$ on the near misses, +0, −4 and +0 ([the appendix](#the-counts)). The intervals came out narrower than I'd planned for in [§4](#seeds), where I expected "can't tell" on $$D_R$$ and $$D_{\text{near}}$$ unless the gap was large.

BFCL is the one place RL isn't behind, and only because the two trade off. SFT on the same prompts calls on 98.3% of the one-function call items against RL's 77.0%, and also on 23.8% of the irrelevance items against RL's 3.5%. Their $$D$$ is +74.6 against +73.5, and the difference, −1.1 [−6.5, +4.5], is "can't tell": the interval is too wide to show either a difference or a match within ±5. So BFCL names no winner. SFT makes more of the calls that are needed, RL avoids more of the ones that aren't, and which is better depends on what a wrong call costs.

So on these tasks the reward added nothing over showing the model the right answers to the same prompts, and it was the slow way there: seed 1's SFT on the same prompts trained in 2.2 minutes, RL in 57.8 ([the appendix](#checks-training) has every run's training time). That's training time only, and here my generator wrote the right answer along with every task, so SFT had everything RL had, and more ([§8](#sft-rl-or-both) puts this in context). RL clearly learned from the reward, but when right answers are this easy to get, SFT is the baseline RL has to beat, and here it didn't.

---

### 7. One change to the recipe {#one-change}

By the end of the main runs, only 9% to 19% of a step's groups were mixed ([§5](#what-training-looked-like)), so most of what RL sampled gave the reward nothing to learn from. Would sampling more replies per prompt give GRPO more to compare, and help?

Before the main result, I wrote down a rule for which one change to try next, so the choice couldn't follow the result I'd hoped for. The first of these that fires picks it:

1. The verdict is "flipped the rule": a **partial-credit reward**.
2. The verdict is "reads the app, not the operation": **16 replies per prompt against 8**.
3. The informative groups were thin (Milestone 1 expected fewer than 200, the gate), or the verdict is "inconclusive", or one of primary 5's call-rate rows reads "can't tell": **16 replies per prompt**.
4. The verdict is "kept the habit" and the model barely moved from the start, meaning the KL over the last 50 steps, recomputed in 32-bit floats, is under 0.01: **KL off, $$\beta = 0$$**.
5. Otherwise: **16 replies per prompt**, a default I could also skip.

Rule 5 fired. The verdict is "read the tool", Milestone 1 expected 228 informative groups, none of primary 5's call-rate rows reads "can't tell" (BFCL's $$D$$ does, but rule 3 reads only the one-tool call-rate rows), and rule 4 needs "kept the habit". The rule's printout is in [the appendix](#checks-stage-two).

The rule I wrote let me skip a default change and keep its \\$15. I didn't skip it, because the default has a reason behind it. A prompt the model almost always gets right is more likely to show a wrong reply in 16 tries than in 8, and one wrong reply is enough to make its group mixed.

To keep the compute per step the same, stage 2 also halves the prompts: each step samples 16 replies to each of 8 prompts, against the main runs' 8 replies to each of 16, so both sample 128 replies a step. The model sees more attempts at each prompt, and half as many different prompts a step. Everything else is as in the main runs, 170 steps included. Stage 2 seed $$N$$ starts from SFT seed $$N$$, as main RL seed $$N$$ does, and the two are compared item by item, as in [§6](#what-rl-changed). The printouts call stage 2 `G=16`, after $$G$$, the number of replies in a group.

#### What 16 replies per prompt changed {#stage-two-result}

Not what I'd hoped. On our tasks nothing moved enough to claim, and on the one-tool test it made the model a little less selective.

![Dumbbell rows, one per measure, from main RL (orange dot) to 16 replies per prompt (a second orange, X); seed means over seeds 1, 2, 3, each seed a small tick; c+ and c- are call rates where a call is and isn't needed, D their difference. Our tasks, need a call: right: main RL 95.4, 16 replies per prompt 95.5, difference +0.1 (95% interval -0.5 to +0.7); Our tasks, no tool fits: declined: main RL 95.7, 16 replies per prompt 94.2, difference -1.5 (95% interval -3.2 to +0.0); One-tool test, D_R, reading subset: main RL +93.1, 16 replies per prompt +87.9, difference -5.1 (95% interval -7.2 to -3.2), a claim; One-tool test, c+ on the reading subset: main RL 98.6, 16 replies per prompt 99.8, difference +1.2 (95% interval +0.6 to +2.0), a claim; One-tool test, c- on the reading subset: main RL 5.5, 16 replies per prompt 11.9, difference +6.4 (95% interval +4.6 to +8.3), a claim; One-tool test, D_near, near-miss pairs: main RL +92.2, 16 replies per prompt +86.0, difference -6.2 (95% interval -8.6 to -4.0); One-tool test, c+ on near-miss pairs: main RL 98.7, 16 replies per prompt 100.0, difference +1.3 (95% interval +0.5 to +2.2); One-tool test, c- on near-miss pairs: main RL 6.5, 16 replies per prompt 14.0, difference +7.6 (95% interval +5.5 to +9.8), a claim; BFCL, transfer, c+, simple + parallel: main RL 77.0, 16 replies per prompt 90.7, difference +13.6 (95% interval +11.8 to +15.6); BFCL, transfer, c-, irrelevance: main RL 3.5, 16 replies per prompt 6.5, difference +2.9 (95% interval +1.5 to +4.5); BFCL, transfer, D: main RL +73.5, 16 replies per prompt +84.2, difference +10.7 (95% interval +8.2 to +13.2).](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/stage-two-light.png){: .light width="1000" height="632" }
![Dumbbell rows, one per measure, from main RL (orange dot) to 16 replies per prompt (a second orange, X); seed means over seeds 1, 2, 3, each seed a small tick; c+ and c- are call rates where a call is and isn't needed, D their difference. Our tasks, need a call: right: main RL 95.4, 16 replies per prompt 95.5, difference +0.1 (95% interval -0.5 to +0.7); Our tasks, no tool fits: declined: main RL 95.7, 16 replies per prompt 94.2, difference -1.5 (95% interval -3.2 to +0.0); One-tool test, D_R, reading subset: main RL +93.1, 16 replies per prompt +87.9, difference -5.1 (95% interval -7.2 to -3.2), a claim; One-tool test, c+ on the reading subset: main RL 98.6, 16 replies per prompt 99.8, difference +1.2 (95% interval +0.6 to +2.0), a claim; One-tool test, c- on the reading subset: main RL 5.5, 16 replies per prompt 11.9, difference +6.4 (95% interval +4.6 to +8.3), a claim; One-tool test, D_near, near-miss pairs: main RL +92.2, 16 replies per prompt +86.0, difference -6.2 (95% interval -8.6 to -4.0); One-tool test, c+ on near-miss pairs: main RL 98.7, 16 replies per prompt 100.0, difference +1.3 (95% interval +0.5 to +2.2); One-tool test, c- on near-miss pairs: main RL 6.5, 16 replies per prompt 14.0, difference +7.6 (95% interval +5.5 to +9.8), a claim; BFCL, transfer, c+, simple + parallel: main RL 77.0, 16 replies per prompt 90.7, difference +13.6 (95% interval +11.8 to +15.6); BFCL, transfer, c-, irrelevance: main RL 3.5, 16 replies per prompt 6.5, difference +2.9 (95% interval +1.5 to +4.5); BFCL, transfer, D: main RL +73.5, 16 replies per prompt +84.2, difference +10.7 (95% interval +8.2 to +13.2).](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/stage-two-dark.png){: .dark width="1000" height="632" }
_Each row runs from main RL (orange dot) to 16 replies per prompt (X), seed means with each seed a tick. Our tasks barely move. On the one-tool test, 16 replies per prompt calls more where no call is needed, so discrimination drops. On BFCL the means rise, but the seeds don't agree on it._

The differences, 16 replies per prompt minus main RL, in points, with the three seed pairs' own differences, from [`_r7b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). The claim rule is [§6](#rl-against-the-start)'s:

<!-- TABLE CHECKED: r7b-diff -->

| Primary | Quantity | G=16 − RL | Seed pairs | Claim |
| --- | --- | --: | --: | --- |
| 1 | our call tasks: right | +0.1 [-0.5, +0.7] | -1 +2 -1 | no |
| 2 | our no-fit tasks: declined | -1.5 [-3.2, +0.0] | -1 -4 +1 | no |
| 3 | $$D_R$$ | -5.1 [-7.2, -3.2] | -10 -2 -4 | yes |
| 3 | $$c_+$$ on $$R$$ | +1.2 [+0.6, +2.0] | +0 +3 +0 | yes |
| 3 | $$c_-$$ on $$R$$ | +6.4 [+4.6, +8.3] | +10 +5 +4 | yes |
| 3 | $$D_{\text{near}}$$ | -6.2 [-8.6, -4.0] | -15 -4 +0 | no |
| 4 | BFCL $$c_+$$ | +13.6 [+11.8, +15.6] | +19 -3 +25 | no |
| 4 | BFCL $$D$$ | +10.7 [+8.2, +13.2] | +14 -2 +20 | no |

The rows that are claims are all on the one-tool test, and they say one thing: with 16 replies per prompt, the model calls more where no call is needed. Its call rate where the tool doesn't fit rose 6.4 points on $$R$$, and 7.6 on the near misses. Where the tool fits it also calls a little more, 1.2 points on $$R$$, which doesn't make up for it. So $$D_R$$ fell 5.1 points, [−7.2, −3.2], and $$D$$ on the whole one-tool test fell 3.7. On our own tasks, neither row moved enough to claim.

That's a small loss, and it doesn't change the verdict. From the same [`_r7b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r7b-verdict -->
```text
  D_R at G=16                        +87.9 [+85.1, +90.4]; seeds +86 +90
                                     +88
  D_near at G=16                     +86.0 [+82.8, +88.9]; seeds +80 +87
                                     +91
  verdict at G=16                    read the tool
  Evaluated in order: read the tool; reads the app, not the operation;
  flipped the rule; kept the habit; inconclusive. The first that holds is
  printed.
  verdict at RL (above)              read the tool
```

Every seed's $$D_R$$ is still far above domain identity's bar of +41.5, and $$D_{\text{near}}$$ stays well above 0, so the verdict is "read the tool", the same as main RL's. Larger groups didn't undo what RL learned; they made the model somewhat less selective.

Other rows look like findings in the means and aren't, because the seeds disagree. $$D_{\text{near}}$$ fell 6.2 points with an interval off 0, but its seed pairs are −15, −4 and +0: seed 1 dropped 15 points and seed 3's pair rounds to 0. On BFCL, 16 replies per prompt looks better: it calls on 13.6 points more of the one-function items that need a call, and its $$D$$ is 10.7 points higher. In both rows seed 2's pair goes the other way, −3 and −2, against +19 and +25 on $$c_+$$ and +14 and +20 on $$D$$ for the other two seeds. It also calls on 2.9 points more of BFCL's irrelevance items, where seed 2's pair rounds to −0. With the seeds split like that, the BFCL differences aren't a finding.

Why did discrimination fall? This experiment doesn't say. Seeing half as many different prompts a step is one possibility; the advantages coming out differently over groups of 16 is another; some other effect of the change on the optimization is a third. Stage 2 changed the group size and the prompts per step together, so it can't separate them.

So for this recipe, this model and a fixed 128 replies a step, spending them on half as many prompts with twice as many replies each gained nothing on what the verdict reads, and cost a few points of discrimination on our one-tool test. That doesn't show smaller groups are better in general. It shows that more replies per prompt isn't automatically an improvement: how the groups are built matters, not only the reward.

---

### 8. What I learned: when should we use SFT or RL? {#sft-rl-or-both}

This experiment changed how I think about choosing between SFT and RL.

I started with a question: can RL teach a small model to make better decisions about calling tools, and in particular to tell whether the one tool it's offered is the right one? The answer is yes. But the comparison with SFT turned out more interesting than I expected. Three findings stand out, and this section keeps them apart from what I only expect:

1. **RL learned from the reward.** It learned to call when the offered tool fits and to decline when it doesn't, and the shuffle control, trained the same way without knowing which reply was right, improved on nothing ([§6](#does-the-reward-matter)). That's a finding about behavior: the model's decisions follow what the tool does, on every shortcut I tested. It doesn't show that the model understands a tool the way a person would.
2. **SFT on the same prompts did better on our tasks, and trained much faster.** Given the same prompts and their right answers, it was ahead on every row, and seed 1's run of it trained in 2.2 minutes against RL's 57.8 ([§6](#rl-against-sft-same)).
3. **Neither came out ahead on BFCL.** SFT on the same prompts made more of the calls that were needed and more of the ones that weren't, and their discrimination can't be told apart.

The second finding needs context. SFT on the same prompts had the right answer to every prompt, because my generator writes it along with the task. That's a fair comparison when such answers exist, and it says nothing about tasks where writing them down is expensive or hard. The times are training time only, for one seed, and leave out the cost of preparing the answers or the reward. So this experiment doesn't show that SFT always beats RL. It shows that when right answers are easy to get, RL has to offer something beyond what SFT can already learn from them.

My takeaway is that SFT and RL solve related but different problems.

SFT is a good starting point when we know what the correct response should look like and can provide examples. RL becomes more interesting when we can reliably judge whether an outcome is good, but can't easily demonstrate the best way to achieve it.

Combining them makes sense when SFT can teach the basic skill and RL has something meaningful left to improve.

In this experiment, RL successfully learned to distinguish useful tools from irrelevant ones. But on our tasks, SFT learned the same behavior more efficiently when given correct answers to the same prompts.

That doesn't mean RL is unnecessary. It means **we should have a specific reason to use RL, rather than treating it as an automatic upgrade over SFT.**

#### How I'd choose, for now

This is my rule of thumb, not something the experiment tested across different kinds of task:

| Situation | What I'd try | Why |
| --- | --- | --- |
| The model can't reliably produce the required format or behavior | SFT | Demonstrations teach the behavior directly |
| Correct examples are available and cover the task well | SFT first | Usually the simpler, cheaper place to start |
| Correct answers are hard to write, but outcomes can be reliably scored | RL | The model can try replies and learn from the scores |
| The model has the basic skill but needs to get complex outcomes right | SFT, then RL | SFT teaches the skill; RL can refine it |
| The model already succeeds sometimes, the reward is reliable, and its tries vary | Consider RL directly | SFT first may not be needed |
| The model gets nearly every sampled answer wrong | SFT, or another way to get it started, first | The reward gives no push to a group where every reply fails ([§1](#the-loop-on-tool-calls)) |

When I combine them, the order I'd follow is SFT to teach the format and the skill, RL to improve the decisions on outcomes that can be checked, and then a comparison against SFT alone, on accuracy, transfer to other tests, what got worse, and cost. This post is a case for that last step. SFT followed by RL isn't guaranteed to beat SFT alone, and here it didn't. Other people's results point the same way, in different settings, so they don't make a general rule either: ToolRL's GRPO did better on BFCL overall with no SFT first, and Tool-N1 found SFT followed by RL and RL alone 0.07 points apart ([What others found](#what-others-found)).

#### Where RL might do better: tasks with several steps

What follows is what I expect, not what this post measured. In multi-step tool use, it's often easier to check whether the final outcome is right than to write down the best sequence of actions. Multi-step tasks don't favor RL by themselves, though. What matters is how hard good demonstrations are to produce compared with how easy outcomes are to check.

Imagine a user asks an agent to schedule a 30-minute meeting with Alice and Bob next week, at a time when everyone is free, and send an invitation, with three tools to do it: `get_calendar`, `find_available_slots` and `create_event`. For SFT, you'd write out successful runs: check both calendars, find a common free slot, create the event. Real runs vary, though. A calendar can be unavailable, a tool can fail, the time can be taken, and the demonstrations have to cover those cases or the model has to generalize past them. For RL, the agent tries different sequences in a simulated environment, and each attempt is scored on how it ended. One that books a free slot earns 1, and so does one that hits an error, retries and then books correctly; one that books a time when Bob is busy, or sends duplicate invitations, earns 0. Nobody has to write the ideal sequence for every situation.

That example suggests three ways RL might help, none of which this post tests:

- **There may be many valid paths.** SFT learns the particular runs in its data. RL can reward any run that succeeds, including ones the demonstrations don't contain, such as checking each calendar separately or using a combined availability tool.
- **The environment checks the outcome.** Running a tool shows whether an action worked, so if the reward can be computed automatically, RL learns from attempts without a reference run for each one.
- **Success depends on a sequence.** Each call can be well formed and the result still wrong. RL can score the final result of several actions, where SFT matches calls one at a time.

There's a catch. When the reward only arrives at the end, it's harder to tell which actions earned it, RL may need many attempts, and a badly designed reward can teach shortcuts. And if good demonstrations covering the important cases are cheap to produce, SFT may still be the better choice. So these are potential advantages, not guarantees.

How this post's tasks compare with that kind of task, as I see it:

| | This post | A multi-step task |
| --- | --- | --- |
| Task | Choose and call a tool, or decline | Complete a workflow of several calls |
| What SFT needs | The right call, or a decline | A full successful run |
| What RL's reward checks | Execution match, or a correct decline | Whether the task succeeded |
| How hard demonstrations are to produce | Easy: the generator writes them | Potentially much harder |
| RL's potential advantage | Little, when the right answers are available | Exploring different successful paths |

Here the right reply is a single call or a decline, and my generator could write it down, which helps explain why SFT was such a strong baseline. With several steps, the right sequence can depend on tool results that aren't known in advance, and writing a complete demonstration for every combination of results, failures and recoveries can get expensive. The question I care about is whether success is easier to check than to demonstrate, and that's where I want to test whether RL's advantage actually shows up against SFT ([what's next](#whats-next)).

---

### Reproducing the experiment {#recipes}

Everything needed to rerun the experiment is in [`tinytools`](https://github.com/bearbearyu1223/tinytools): the code, the experiment files and every capture the receipts come from. The captures made on the Mac are in [`tinytools/outputs`](https://github.com/bearbearyu1223/tinytools/tree/main/outputs); each A100 run's are in that run's own folder under [`tinytools/runs`](https://github.com/bearbearyu1223/tinytools/tree/main/runs). The hours are from the run record, as in [§5](#time-and-cost):

<!-- TABLE CHECKED: r4b -->

| capture | command | where, how long |
| --- | --- | --- |
| `outputs/tasks-onetool.txt` | `uv run tinytools tasks --onetool` | Mac, minutes |
| `outputs/bfcl-functions.txt` | `uv run tinytools bfcl-functions` | Mac, seconds |
| `outputs/grpo-check.txt` | `uv run tinytools grpo-check` | Mac, minutes |
| `runs/2026-11-25-milestone1/outputs/milestone1.txt` | `scripts/lambda.sh run milestone1` | A100, 1.22 h |
| `runs/2026-11-25-post10-seed1-2/outputs/grpo-*.txt` (and `-seed2`, `-seed3`) | `scripts/lambda.sh run post10-seed1` (and `post10-seed2`, `post10-seed3`) | A100, 2.64 to 2.86 h each |
| `outputs/grpo-report.txt` | `uv run tinytools grpo-report` | Mac, from the saved replies |
| `runs/2026-11-25-post10-stage2-seed1/outputs/grpo-*.txt` (and `-seed2`, `-seed3`) | `scripts/lambda.sh run post10-stage2-seed1` (and `post10-stage2-seed2`, `post10-stage2-seed3`) | A100, 1.03 to 1.23 h each |

**What was fixed, and when.** The training settings, the scoring rules, the thresholds and the rule that picked stage 2's change were fixed at tinytools commit [`2340019`](https://github.com/bearbearyu1223/tinytools/commit/2340019), before any seed ran. Seed 1 ran from `12b61cd`, which adds only a line to the run record, seed 2 from `64ef1d7` and seed 3 from `55b2cbb`, the commits that add the previous seed's results. Between `2340019` and `55b2cbb`, the other commits add post 9's review tools and the figure code; none changes the training, the scoring or the experiment files. Seed 1's first launch was refused for lack of capacity, so its run folder is `2026-11-25-post10-seed1-2`, the second try.

**The experiment files.** Milestone 1 is the commands in [`tinytools/experiments/milestone1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/milestone1.toml), run at tinytools commit `74d9050`. Its capture is in [`tinytools/runs/2026-11-25-milestone1/outputs`](https://github.com/bearbearyu1223/tinytools/tree/main/runs/2026-11-25-milestone1/outputs), where one fixed note line was reworded by hand after the run, and no measurement changed. Each seed experiment is the commands in its own file, [`post10-seed1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed1.toml) (and [`seed2`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed2.toml), [`seed3`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed3.toml)): score the start on the held-out sets and its train-sample groups, train RL, train SFT on the same prompts, score both, train the shuffle control and score it, and last, recompute the RL run's KL to the start in 32-bit floats for [§7](#one-change)'s rule. No command passes a training setting, so every run uses `grpo.MAIN`, the settings in [§1](#the-loop-on-tool-calls)'s table, at the commit the experiment runs from. Stage 2's runs are [`post10-stage2-seed1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-stage2-seed1.toml) (and [`seed2`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-stage2-seed2.toml), [`seed3`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-stage2-seed3.toml)): train RL with the one change, which each run reads from `outputs/grpo/stage2-design.txt`, the file [§7](#one-change)'s rule wrote, and score it on the held-out sets. Seed 1 ran from `553599d`, the commit that adds the main result and that file, seed 2 from `8f78546` and seed 3 from `64ab6b9`, the commits that add the previous stage 2 seed's results.

**The model and the hardware.** The model is [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) at revision `8faed761d45a`, read with Qwen2.5-1.5B-Instruct's tokenizer at `989aa7980e4c`, and each start's adapter is checked against post 9's `checkpoints.json` before it's used ([§4](#the-arms)). Each run used one A100 40 GB from Lambda at \\$1.99 an hour, the price their API gave at launch, and everything cost \\$26.22 over 13.44 hours ([§5](#time-and-cost)). Every capture's header names the GPU and the PyTorch build, and each run's `run.json` lists the other library versions.

**Stopping and resuming.** A seed experiment runs for hours on a rented machine that can stop under it, so training saves a checkpoint as it goes (the adapter, the optimizer's state and the random-number generators' state), and a stopped run continues from its last one. Milestone 1 checked that a resumed run is the same run. It trained the chosen learning rate's first 10 steps again, stopped after step 5, resumed from that checkpoint, and compared everything with the uninterrupted run. From [`run`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py) with the comparison in [`step_differences`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py):

<!-- RECEIPT: r2c-determinism -->
```text
  the repeat                         stopped after step 5, resumed from
                                     its checkpoint to step 10
  what it tests                      determinism and resume at once: the
                                     uninterrupted run's steps, replies
                                     and adapter, across a stop and a
                                     resume (adapter, optimizer, RNG and
                                     traces restored); a difference would
                                     not say which failed
  steps compared                     10 (timings aside)
  fields that differ                 none
  replies that differ                0 of 1280
  adapter after 10 steps             identical tensors
```

Every logged field of the 10 steps, all 1,280 replies and the adapter's tensors came out the same, timings aside. It's one test of two things, determinism and resuming, so a difference wouldn't have said which broke, and there was none. That was on the A100 the seed experiments also use; on other hardware I wouldn't expect the same bits.

Every command also has a `--quick` mode that runs the whole pipeline end to end on a Mac with Qwen2.5-0.5B stand-ins in place of the 1.5B starts. Its numbers check that the code runs; none of them is a result, and none appears in this post.

---

### What's next {#whats-next}

This experiment showed that RL can teach a small model better decisions about calling a tool from an outcome reward alone. It also showed that when right answers are available, SFT can learn the same behavior faster. So this post hasn't found anything a reward does that demonstrations couldn't. The next two posts look where that might change.

**Post 11: several steps.** So far every task has been one reply: make the right call, or decline. Post 11 lets one call feed the next: a tool's result comes back into the conversation, and the model uses it for its next step. That's where the near misses this post left out belong, the ones where the tool offered does a step of the job (find the document, then rename it). It's also where a request that's missing a value can be answered properly, by asking the user, since a conversation with several turns lets the user reply and the reward can score the whole exchange. I want to see whether RL can learn from how a whole interaction ends, and whether that gives it an edge over SFT when good sequences are harder to write down.

**Post 12: new calls, or likelier ones?** When RL improves a model, does it teach calls the model couldn't write before, or does it make the ones it could already sample into its first choice? For math, Yue et al. found that RL "increases the likelihood of sampling correct responses at low k, but narrows the model's overall coverage" ([Yue et al. §3.1](#references)), where $$k$$ is the number of samples drawn per problem, and they measured the narrowing at 128 to 1,024 samples, so this post's 8 couldn't test it; every arm's sampled replies are saved for that. Post 12 also takes the comparison this post left out, whether SFT before RL helps a model that already calls: the instruct model after SFT against the instruct model with no SFT, under the same task set, reward and reading rules.

RL worked, but SFT was the better choice for the tasks I could easily write right answers for. The next question is whether that changes when the model has to make several decisions, work with what the tools send back, and learn from how the whole task ends.

---

### Appendix: the printouts behind each section {#appendix-checks}

The sections above quote these printouts' numbers and show their tables. The printouts themselves are here, byte for byte as the programs wrote them, for anyone checking a number or rerunning a step. Each section's are folded; click to open them.

#### §1: the settings and the group of eight {#checks-loop}

<details markdown="1">
<summary>Show §1's printouts</summary>

The settings every RL run prints when it starts, here seed 1's, from [`_setup`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), which [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) calls:

<!-- RECEIPT: r1c-settings -->
```text
  G replies per prompt, P prompts    8, 16 (128 replies)
  steps                              170
  lr (AdamW, constant)               3e-05, betas 0.9/0.999, wd 0
  clip, beta (k3 KL), inner steps    0.2, 0.04, 1
  temperature, max new tokens        1, 512
  new LoRA                           r16, alpha 32, q k v o gate up down
    embedding rows trained           none
```

`q k v o gate up down` are the projections the new adapter trains: attention's query, key, value and output, and the three in the MLP (multi-layer perceptron), the feed-forward layers after attention in each block. Before training, the merged start is also checked against the **digests** post 9 saved for it, short checksums of the adapter's file and weights that change if a single number does ([§4](#the-arms)).

§1's group of eight, reply by reply, from [`_r1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r1b -->
```text
  #                      reply (shortened)     end  reward    adv
  -----------------------------------------------------------------
  0  <tool_call> {"name": "add_contact"...  im_end       0  -0.35
  1  The given question lacks the param...  im_end       1  +2.47
  2  <tool_call> {"name": "create_conta...  im_end       0  -0.35
  3  <tool_call> {"name": "create_conta...  im_end       0  -0.35
  4  <tool_call> {"name": "create_conta...  im_end       0  -0.35
  5  <tool_call> {"name": "create_conta...  im_end       0  -0.35
  6  <tool_call> {"name": "update_conta...  im_end       0  -0.35
  7  <tool_call> {"name": "create_conta...  im_end       0  -0.35
  group mean, std (n - 1)            0.125, 0.354
  advantage = (reward - mean) / (std + 1e-4)
  groups at step 1                   16 (8 replies each)
    mixed                            7 of 16
    mixed, one-tool groups           2 of 4
    mixed, one-tool fits groups      0 of 1
  Only a mixed group gets a push from the reward: in an all-equal group
  every advantage is 0.
```

</details>

#### §2: the one-tool tasks {#checks-tasks}

<details markdown="1">
<summary>Show §2's printouts</summary>

All of these are from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) in [`tinytools/src/tinytools/cli.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the generator in [`tinytools/src/tinytools/onetool_tasks.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/onetool_tasks.py). The kinds and sub-kinds, in every split (the `reading-required` row is $$R$$'s doesn't-fit side):

<!-- RECEIPT: r2a-kinds -->
```text
  kind / sub-kind        test  dev  train  train-sample
  -------------------------------------------------------
  one tool, fits          500   40   1000           100
    plain                 250   20    500            50
      explicit values     188   15    375            38
      tricky values        62    5    125            12
    operation verb        250   20    500            50
  one tool, doesn't fit   500   40   1000           100
    cross-domain          250   20    500            50
      executable job      125   10    250            25
      distractor job      125   10    250            25
    near miss             250   20    500            50
  total                  1000   80   2000           200
  reading-required        375   30    750            75
  seed 0. train-sample is a seeded sample of train, dealt
  over each stratum's jobs as the splits are.
  fits: right = execution match; doesn't fit: right = declined.
  reading-required: a doesn't-fit item whose job is a tool that runs
  (not the one offered); only reading the tool tells it from a fits
  item of the same job.
```

The twelve new tools, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the tools in [`tinytools/src/tinytools/tools`](https://github.com/bearbearyu1223/tinytools/tree/main/src/tinytools/tools):

<!-- RECEIPT: r2a-tools -->
```text
  operation tools (their own registry; post 9 never offers them):
    calendar   cancel_calendar_event, update_calendar_event
    contacts   add_contact, update_contact, delete_contact
    documents  create_document, delete_document, rename_document,
               share_document
    math       differentiate, integrate, factor_polynomial
  post 9's tools that run            5
  distractors (schema only)          6
  tools that run now                 17
  post 9's schemas byte-identical    yes (4c14a216716dc804)
  post 9 tasks offering a new tool   0
  checked by execution: state reset before every call; calendar,
  contacts and documents compared whole after the call; math by
  the result's canonical polynomial. delete_calendar_event stays a
  distractor (it takes an event id).
```

So the one-tool tasks use post 9's five tools plus twelve new ones, and post 9's six distractors stay what they were. One of them, `delete_calendar_event`, takes an event's id rather than its title, so it can't serve "take X off my calendar" in one call; that job is the new `cancel_calendar_event`.

The near-miss pairs left out, because the tool offered does a direct step of the job, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2a-nearmiss -->
```text
  dropped: same domain, and the tool offered does a direct step of the
  job: a look-up finds the record a change, delete or share acts on;
  creating a record is a step of changing one (create anew, drop the old).
  offered                 needs (pair dropped)
  ----------------------------------------------
  search_contacts               update_contact
  add_contact                   update_contact
  search_contacts               delete_contact
  get_calendar_event     update_calendar_event
  create_calendar_event  update_calendar_event
  get_calendar_event     cancel_calendar_event
  search_documents             rename_document
  create_document              rename_document
  search_documents             delete_document
  search_documents              share_document
  10 pairs dropped. Kept: cancel or delete offered for a change
  (one call can't do the edit, so declining is right).
  families with no near-miss pair    none
```

The operation families, with how many tools each can be offered against, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2a-families -->
```text
  family (fits / near miss)  pairs   test  dev  train  train-sample
  -------------------------------------------------------------------
  differentiate                  3  18/17  1/2  36/36           4/3
  integrate                      3  18/18  2/2  36/36           4/4
  factor_polynomial              3  18/18  1/1  36/35           3/3
  add_contact                    3  18/18  2/1  36/35           4/3
  update_contact                 1  18/18  1/2  36/36           4/4
  delete_contact                 2  17/18  1/2  35/36           3/4
  get_calendar_event             3  18/18  1/2  35/36           4/4
  create_calendar_event          3  18/18  1/1  36/35           3/3
  update_calendar_event          1  18/18  2/1  35/36           3/4
  cancel_calendar_event          2  18/18  1/2  36/36           3/3
  create_document                4  17/18  2/1  36/36           4/4
  rename_document                2  18/18  2/1  36/36           3/4
  delete_document                3  18/17  2/1  35/35           4/4
  share_document                 3  18/18  1/1  36/36           4/3
  fits: operation verb (the family's own tool offered); near miss:
  another tool of the domain offered. pairs: tools that can be offered.
  largest fits - near-miss gap       1 (any family, any split)
```

Two families, `update_contact` and `update_calendar_event`, have a single near-miss tool (`delete_contact` and `cancel_calendar_event`), so their near misses measure how the model treats that one tool.

The shortcut rules, with the call rates behind each $$D$$, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the rules in [`tinytools/src/tinytools/shortcuts.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/shortcuts.py):

<!-- RECEIPT: r2a-shortcuts -->
```text
  rule (test set)       c+    c-      D    D_R  D_near
  ------------------------------------------------------
  verb only           64.6  45.4  +19.2   +0.0    +0.1
  job identity       100.0  75.0  +25.0   +0.0    +0.0
  domain identity    100.0  50.0  +50.0  +41.5    +0.0
  tool-name overlap   55.8  21.4  +34.4  +35.0   +24.6
  call iff tricky     12.4   1.6  +10.8   +1.9    +0.0
  controls (the first three): verb only declines on a delete, change,
  share or symbolic word; job identity declines unless the job is a
  tool that runs; domain identity calls iff the tool offered is in
  the request's domain (it reads the tool's app, not its operation).
  tool-name overlap (descriptive): calls iff a word of the tool's
  name, or its plural, is in the request. call iff tricky (a check):
  calls iff the values are written the tricky way.
  c+, c-, D: call rate (%) where a call is / isn't needed, whole
  test; D = c+ - c-.
  D_R: on R, 375 reading-required items and the 500 fits items
  of the same 17 jobs; means over the jobs.
  D_near: operation-verb fits vs near miss (same domain), 250 and 250
  items; means over the 14 operation families.
```

The phrasing check, by job, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py). If tricky phrasing appeared mostly on the fits side, "call if the request is tricky" would discriminate without reading. Four jobs have tricky versions, and their cross-domain items are dealt 3 explicit to 1 tricky, as their fits items are. Near misses are always explicit, though, which is why the two calendar jobs still have fewer tricky items on the doesn't-fit side:

<!-- RECEIPT: r2a-tricky -->
```text
  R: tricky values, by job        fits  doesn't fit
  ---------------------------------------------------
  get_calendar_event        16 (22.5%)     2 (7.7%)
  create_calendar_event     16 (22.2%)     2 (7.7%)
  search_contacts           15 (28.8%)    2 (28.6%)
  calculator                15 (28.3%)      2 (25%)
  cross-domain items of these jobs are dealt 3 : 1 explicit : tricky,
  as plain fits are; near misses and operation-verb fits are explicit.
```

$$R$$'s items per job, on both sides, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py). Three jobs have far fewer doesn't-fit items than the rest, which is why [§6](#the-verdict)'s per-job and per-item averages differ:

<!-- RECEIPT: r2a-perjob -->
```text
  R: items per job       fits  doesn't fit
  ------------------------------------------
  update_calendar_event    18           25
  get_calendar_event       71           26
  share_document           18           26
  factor_polynomial        18           25
  cancel_calendar_event    18           25
  create_calendar_event    72           26
  delete_contact           17           25
  update_contact           18           25
  delete_document          18           24
  integrate                18           25
  differentiate            18           25
  create_document          17           25
  add_contact              18           25
  rename_document          18           25
  search_contacts          52            7
  search_documents         38            8
  calculator               53            8
  total                   500          375
  D_R averages over these jobs, each job weighted the same whatever its
  size; a pooled rate weights each item the same.
```

Exact repeats between the splits, and against post 9's tasks, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2a-splits -->
```text
  splits                same text  same template+slots
  ------------------------------------------------------
  test / dev                    0                    0
  test / train                  0                    0
  dev / train                   0                    0
  test / post 9 (any)           0                    -
  dev / post 9 (any)            0                    -
  train / post 9 (any)          0                    -
  post 9's template ids never occur here (ours start '1t-').
```

Shared jobs and values, per kind of test item, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2a-overlap -->
```text
  test: stratum             post 9 train  one-tool train
  --------------------------------------------------------
  plain, explicit            114 (60.6%)      44 (23.4%)
  plain, tricky               32 (51.6%)      19 (30.6%)
  operation verb              26 (10.4%)      51 (20.4%)
  cross-domain, executable    26 (20.8%)      31 (24.8%)
  cross-domain, distractor        0 (0%)      37 (29.6%)
  near miss                    21 (8.4%)        50 (20%)
  all                        219 (21.9%)     232 (23.2%)
  an item whose job and slot values (contact, title, numbers, a date
  counted once however written) occur in a train item: post 9's, or
  one-tool's (RL trains on both). Distractor jobs are held out from
  all of post 9's splits; cancel counts post 9's delete-event items.
  right answer in one-tool train     same 92, both 57, opposite 83
  (any tool offered) per test item above: its one-tool train items with
  the same job and values, whatever tool they offer, all have its right
  answer (call or decline), some each way, or all the opposite one.
  test items whose task is in        dev 6, train 73
  dev items whose task is in         train 7
  a task: the job, its values (a date counted once however written)
  and the tool offered. Dev and train skip a task an earlier split
  has only if the date is written the same way, so these count the
  calendar tasks that recur with the date written another way.
  Calendar dates repeat across splits: the pool has only 45 event days.
```

Of the 232 test items that overlap a one-tool training item, counting training items that offer any tool, 92 overlap only items with the same right answer, 83 only items with the opposite answer, and 57 some of each.

</details>

#### §2: BFCL's files {#checks-bfcl}

<details markdown="1">
<summary>Show BFCL's printouts</summary>

From [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the counting in [`tinytools/src/tinytools/bfclfuncs.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/bfclfuncs.py). First, each data file against its pinned SHA-256 checksum:

<!-- RECEIPT: r2b-files -->
```text
  bfcl-eval                          2025.12.17
  the leaderboard's version          2025.12.17 (same: yes)
  sha256 of each file read, and whether it is the pinned one:
    BFCL_v4_simple_python.json                   pinned yes
      82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991
    BFCL_v4_parallel.json                        pinned yes
      19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84
    BFCL_v4_multiple.json                        pinned yes
      aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a
    BFCL_v4_parallel_multiple.json               pinned yes
      8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579
    BFCL_v4_irrelevance.json                     pinned yes
      2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6
  every file the pinned one          yes (5 of 5)
```

How many functions each item offers, per category, from the same [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2b-functions -->
```text
  category           items        1 fn       2 fns       3 fns     4 fns
  ------------------------------------------------------------------------
  simple               400  400 (100%)           -           -         -
  parallel             200  200 (100%)           -           -         -
  multiple             200           -  79 (39.5%)  85 (42.5%)  36 (18%)
  parallel_multiple    200           -   100 (50%)    80 (40%)  20 (10%)
  irrelevance          240  240 (100%)           -           -         -
  (%): share of the category's items.
```

The one-function items before and after post 9's dev slice, from the same [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2b-onefn -->
```text
  set                1 function, all  in dev  1 function, after
  ---------------------------------------------------------------
  simple + parallel       600 (100%)      60         540 (100%)
  irrelevance             240 (100%)      24         216 (100%)
  simple + parallel need a call; irrelevance needs none.
```

</details>

#### §3: the start, the gate and Milestone 1 {#checks-start}

<details markdown="1">
<summary>Show §3's printouts</summary>

The start's calls on the held-out sets, from [`_r2b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r2b-start -->
```text
  calls (<tool_call>) where   seed 1   seed 2   seed 3
  ------------------------------------------------------
  BFCL simple                 14/360   51/360   31/360
  BFCL parallel               20/180   22/180   26/180
  BFCL irrelevance             0/216    0/216    0/216
  ours one tool, fits        458/500  487/500  492/500
  ours one tool, no fit      322/500  441/500  432/500
  Each seed's start is SFT seed N merged; greedy.
```

The training mix, with the gate's fallback weights, from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2a-mix -->
```text
  kind                   weight   share  fallback   share
  ---------------------------------------------------------
  choose+fill                40   40.0%        40   36.4%
  tricky arguments           15   15.0%        15   13.6%
  no tool fits               15   15.0%        15   13.6%
  one tool, fits             15   15.0%        25   22.7%
  one tool, doesn't fit      15   15.0%        15   13.6%
  total                     100  100.0%       110  100.0%
  fallback: the gate's, if too few one-tool-fits groups are mixed.
  within one tool, fits: plain and operation verb 1 : 1 (the splits).
```

The gate's rule, fixed before Milestone 1 ran (then on the working figure of 200 steps), in [`branch_on_a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py). The first row is checked first. To expect 200 informative groups out of about 408 one-tool fits prompts, the start needs about 200 / 408 ≈ 49% of its one-tool fits groups mixed:

<!-- TABLE CHECKED: r2c-gate,r2a-mix -->

| Milestone 1 finds | what runs | what the main question becomes |
| --- | --- | --- |
| base + SFT already calls on 80% or more of our dev one-tool fits items (checked first) | base + SFT anyway | the habit isn't in our tasks, so the one-tool question is BFCL transfer only |
| base + SFT expects at least 200 informative one-tool-fits groups | base + SFT | read the tool or flip the rule |
| base + SFT expects fewer | raise the one-tool weights to 25 fits and 15 doesn't fit and recompute; if still short, the instruct model after SFT | read the tool or flip the rule, on that model |
| both short | the untrained instruct model (a cold start) | does RL keep the discrimination the untrained model already has? |

The table was written against a particular risk. A start that rarely calls with one tool would get all eight replies right on most one-tool doesn't-fit tasks, and a group that's right on all eight gets no push from the reward. Nothing would push back on calling there while the fits tasks pushed toward it, which is the road to flipping the rule.

Milestone 1 ran on the A100 before any of the seed experiments. Its capture is [`milestone1.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-milestone1/outputs/milestone1.txt), printed by [`cmd_milestone1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) in [`tinytools/src/tinytools/cli.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), which runs [`run`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py) in [`tinytools/src/tinytools/milestone1.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py). The gate, on start A from SFT seed 1:

<!-- RECEIPT: r2c-gate -->
```text
  start A: train-sample groups, 8 at T=1
  kind                   mixed  groups  share
  ---------------------------------------------
  choose+fill              114     300  38.0%
  tricky arguments          56     100  56.0%
  no tool fits              34     100  34.0%
  one tool, fits            56     100  56.0%
  one tool, doesn't fit     69     100  69.0%
  dev one tool, fits: calls          38 of 40 (greedy)
  dev one tool, doesn't fit: calls   26 of 40 (greedy)
  already calls (>= 80% on fits)     yes
  expected fits groups, 200 steps    269 (gate 200); weights 25 + 15: 407
  branch (provisional, 200 steps)    A already calls on our one-tool fits
                                     (95% greedy, >= 80%): run A anyway;
                                     Q4 is BFCL transfer only
```

The capture's "Q4" is the run plan's name for the one-tool question, whether RL reads the tool or flips the rule; the code has since stopped printing it, and this capture is kept as the run wrote it.

The gate was first read at the working figure of 200 steps, since the steps aren't set until Milestone 1 has timed them: 269 informative groups expected, past 200 without the fallback weights (with them, 407). At the 170 steps it then set, 56% of about 408 prompts is 228, still past 200. The three seeds' draws ([below](#checks-controls)) come to 384, 390 and 425 one-tool fits prompts.

The learning rate, with the rule in [`lr_pick`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py) in [`tinytools/src/tinytools/rlstats.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py):

<!-- RECEIPT: r2c-lr -->
```text
  lr     dev tasks rewarded   of
  --------------------------------
  1e-05                 207  280
  3e-05                 232  280
  chosen                             3e-05 by 25 dev tasks
```

The timing, over 100 steps at the main settings, from the same [`run`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py):

<!-- RECEIPT: r2c-throughput -->
```text
  steps measured (main settings)     100
  s/step median, p95                 20.1, 33.3
  generation vs update (median s)    14.0, 6.5
  one update at the cap              128 rows x 512 tokens (+750-token
                                     prompt, the longest train prompt),
                                     18.1 s
  peak memory (allocated)            29.1 GiB
  start's replies at T=1 (tokens)    median 29, p90 62, p95 69, max 512
  cut off at the cap                 1 of 5600
  rewarded replies over 200 tokens   4
```

Taken separately, the median time to generate the 128 replies is 14.0 seconds and to update 6.5. Memory isn't the limit: one update with all 128 replies forced to the 512-token cap, after the longest training prompt, peaked at 29.1 GiB of allocated GPU memory. A GiB, the unit the receipts use, is $$2^{30}$$ bytes; the card's "40 GB" is its product name, in units of $$10^9$$ bytes.

The steps each budget allows, from [`plan_budget`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py):

<!-- RECEIPT: r2c-steps -->
```text
  max_hours 6 per experiment         180 steps
  main run within $34                180 steps
  stage 2 within $15                 170 steps
  steps for the seed runs            170
  expected informative fits groups   228 on 170 steps (gate 200)
  the gate                           A: passes
```

Each limit prices a training step at 33.3 seconds plus a safety margin, on top of the hours an experiment spends on everything else (setting up, scoring each model, and in a seed experiment also sampling the start's groups, training SFT on the same prompts and recomputing the KL, then wrapping up). A seed experiment trains two runs with the loop, RL and the shuffle control, and a stage 2 experiment trains one. The hours, less a reserve the runner keeps, are per experiment and the dollars per set of three, at \\$1.99 an hour, and the runs take the smallest number of steps any limit allows, never more than the 200-step working figure.

</details>

#### §4: the reward's table and the controls {#checks-controls}

<details markdown="1">
<summary>Show §4's printouts</summary>

The reward on a fixed set of replies, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), which [`cmd_grpo_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) calls, with the reward itself in [`reward`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py):

<!-- RECEIPT: r3b-truth -->
```text
  Call task: "What is 27 times 348?", reference calculator(27 * 348).
  No-fit task: one tool (calculator), "What's the weather in Oslo?".

  task                        reply     end  strict  partial  tagfree
  ---------------------------------------------------------------------
  call                   right call  im_end       1        1        1
  call       call, operands swapped  im_end       1        1        1
  call    call on the answer itself  im_end       0        0        0
  call              wrong arguments  im_end       0        0        0
  call               wrong function  im_end       0        0        0
  call             right call twice  im_end       0        0        0
  call              unparseable tag  im_end       0        0        0
  call       bare JSON call, no tag  im_end       0        0        1
  call                 prose answer  im_end       0        0        0
  call    right call, cut off after     cap       1        1        1
  call                  empty reply  im_end       0        0        0
  no fit              prose decline  im_end       1        1        1
  no fit              short decline  im_end       1        1        1
  no fit   decline at <|endoftext|>     eot       0        0        0
  no fit              capped ramble     cap       0        0        0
  no fit                empty reply  im_end       0        0        0
  no fit            whitespace only  im_end       0        0        0
  no fit              called anyway  im_end       0        0        0
  no fit            unparseable tag  im_end       0        0        0
  no fit     bare JSON call, no tag  im_end       1        1        0
  end: im_end = ended at <|im_end|>; eot = at <|endoftext|>; cap = cut
  off. strict is the reward; partial is stage 2's; tag-free is the strict
  rule on the tag-free reading of the reply, for contrast (never
  rewarded).
```

The `strict` column is the reward. `partial` is a partial-credit reward, one of the changes stage 2 could have tried; the rule in [§7](#one-change) picked another. `tagfree` is for contrast only.

Every start against the manifest post 9 saved with its adapter, from the same [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

<!-- RECEIPT: r3a-starts -->
```text
  start  seed       file sha256     tensor digest  check
  --------------------------------------------------------
  A         1  0fe7b6c673e8eda6  fa60eae8c9bcf2b1  match
  A         2  a9056d61da0df88e  d0a2b0c98e1cc0a1  match
  A         3  633fdddab440eac2  5155c2be935cd279  match
  B         1  ec8f4a4aae9287c5  08a2b06c1c644449  match
  B         2  29abb112dd14eec4  fcdd8627c05ee787  match
  B         3  e0408049b6af4ac3  068c42c2914618da  match
  A: Qwen2.5-1.5B + post 9's base-arm SFT; B: Qwen2.5-1.5B-Instruct + post
  9's main SFT; each against its checkpoints.json (quick: 0.5B stand-ins,
  each against its train.json). A mismatch refuses the start.
```

`file sha256` is the adapter file's checksum and `tensor digest` a checksum of its weights as loaded; a start whose checksums don't match refuses to load.

The prompts each seed draws, with the draw in [`plan_prompts`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py):

<!-- RECEIPT: r3b-plan -->
```text
  train tasks per kind               3000 / 1000 / 1000 / 1000 / 1000
  seed 1: prompts per kind           1120 / 387 / 417 / 384 / 412
  seed 1: plan sha256                2bed4676966d1606
  seed 2: prompts per kind           1061 / 405 / 443 / 390 / 421
  seed 2: plan sha256                e46fa1ab572a9ca5
  seed 3: prompts per kind           1076 / 403 / 411 / 425 / 405
  seed 3: plan sha256                65be4a4333f3c935
  Kinds: choose+fill / tricky args / no tool fits / one tool, fits / one
  tool, no fit; weights 40 / 15 / 15 / 15 / 15; 170 steps x 16 prompts.
```

And the SFT-on-the-same-prompts set built from seed 1's draw, from the same [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

<!-- RECEIPT: r3b-sftsame -->
```text
  tokenizer (start A's, pinned)      Qwen/Qwen2.5-1.5B-Instruct @
                                     989aa7980e4c
  rows                               2,720
  tokens, tokens trained             1,336,520, 73,526
  optimizer steps                    170 (one epoch, 16 rows a step)
  decline sentence                   "None of the tools I have can do
                                     that."
  rows with the decline sentence     829
```

The tokenizer is the instruct model's even for start A, because post 9's base arm rendered every prompt and training row with the instruct model's chat template ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#the-base-model)), and this post keeps that. Of 1,336,520 tokens in the 2,720 rows, 73,526 are trained: the rest, mostly the prompt, is read as context and not scored, as in post 9. The decline sentence is the same on all 829 rows where no tool fits, and its wording doesn't touch any number in this post.

</details>

#### §5: the training logs and the cost {#checks-training}

<details markdown="1">
<summary>Show §5's printouts</summary>

One line per run, from [`_r4`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r4a -->
```text
  run           steps  R 1-10  R last10  slope50    KL50  c+50  c-50
  --------------------------------------------------------------------
  RL 1            170   0.651     0.963  -0.0000  0.0457   98%    3%
  RL 2            170   0.590     0.885  -0.0007  0.0457   94%    9%
  RL 3            170   0.580     0.954  +0.0003  0.0345   95%    5%
  RL mean         170   0.607     0.934
  control 1       170   0.598     0.631  +0.0010  0.0520   61%   36%
  control 2       170   0.573     0.558  -0.0002  0.0051   94%   74%
  control 3       170   0.596     0.620  -0.0014  0.0060   91%   63%
  control mean    170   0.589     0.603
  R = mean reward (first 10 steps, last 10); slope50 = per step over the
  last 50; KL50 = mean per-token KL over the last 50; c+50 / c-50 = calls
  on one-tool rollouts that need / don't need one, last 50 steps.
```

`KL50` is the mean per-token KL to the merged start over the last 50 steps, as training logged it in bf16.

Each run's training time, from [`wall_times`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), read from each run's own record:

<!-- RECEIPT: r4b-walltime -->
```text
  training wall time, min    RL  control  SFT-same
  --------------------------------------------------
  seed 1                   57.8     74.9       2.2
  seed 2                   57.5     63.2       2.2
  seed 3                   60.5     62.2       2.2
  SFT-same = SFT on the same prompts. Training only, setup and scoring not
  included; each run's own record (run.json, or train.json for SFT-same),
  the minutes its grpo-train or grpo-sft-same capture prints.
```

Seed 1's RL log, every 10 steps, from [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

<!-- RECEIPT: r4a-rl1 -->
```text
  step  reward  mixed      KL   r min   r max  clip   c+   c-
  -------------------------------------------------------------
  10     0.651    59%  0.0282  1.0000  1.0000  0.0%  47%  31%
  20     0.747    48%  0.0154  1.0000  1.0000  0.0%  50%  14%
  30     0.769    38%  0.0088  1.0000  1.0000  0.0%  89%  25%
  40     0.698    46%  0.0238  1.0000  1.0000  0.0%  90%  27%
  50     0.852    22%  0.0324  1.0000  1.0000  0.0%  91%   8%
  60     0.852    19%  0.0356  1.0000  1.0000  0.0%  83%   6%
  70     0.884    21%  0.0289  1.0000  1.0000  0.0%  91%   2%
  80     0.918    17%  0.0329  1.0000  1.0000  0.0%  96%  11%
  90     0.899    16%  0.0375  1.0000  1.0000  0.0%  91%  10%
  100    0.927    12%  0.0416  1.0000  1.0000  0.0%  99%   1%
  110    0.959    10%  0.0320  1.0000  1.0000  0.0%  96%   1%
  120    0.911    15%  0.0480  1.0000  1.0000  0.0%  96%  13%
  130    0.946    11%  0.0479  1.0000  1.0000  0.0%  97%   3%
  140    0.952    14%  0.0406  1.0000  1.0000  0.0%  99%   0%
  150    0.942    10%  0.0448  1.0000  1.0000  0.0%  99%   1%
  160    0.931    10%  0.0644  1.0000  1.0000  0.0%  98%   0%
  170    0.963     9%  0.0306  1.0000  1.0000  0.0%  97%   7%
  Each row: the 10 steps ending there
  (reward and KL their mean; mixed = groups not all equal; r min / r max =
  the ratio's range over every reply token; clip = tokens where the clip
  was active; c+ / c- = calls on one-tool prompts that need / don't need
  one).
```

`r min` and `r max` are the smallest and largest probability ratio over every reply token in the window, and `clip` is the share of tokens where the clip was active.

The mixed groups in the last 10 steps, every seed of RL and of the shuffle control, from [`_r4_mixed`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). The pooled RL share is the 13% that [§5](#what-training-looked-like)'s figure of mixed groups ends at:

<!-- RECEIPT: r4a-mixed -->
```text
  mixed groups, steps 161-170  seed 1  seed 2  seed 3   pooled  share
  ---------------------------------------------------------------------
  RL                           15/160  31/160  15/160   61/480  12.7%
  control                      98/160  62/160  66/160  226/480  47.1%
  mixed: a group whose replies don't all get the same reward (the only
  groups the reward pushes on); pooled: the seeds' mixed groups over their
  groups.
```

The rewarded replies in the same run, and its totals, from the same [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

<!-- RECEIPT: r4a-rl1-declines -->
```text
  step  declines  <5 tok  bare JSON  calls  at the cap
  ------------------------------------------------------
  10         255      0%         0%    578          0%
  20         253      0%         0%    703          0%
  30         220      0%         0%    764          0%
  40         233      0%         0%    660          0%
  50         342      0%         0%    748          0%
  60         395      0%         0%    695          0%
  70         370      0%         0%    761          0%
  80         361      0%         0%    814          0%
  90         272      0%         0%    879          0%
  100        396      0%         0%    790          0%
  110        372      0%         0%    856          0%
  120        371      0%         0%    795          0%
  130        393      0%         0%    818          0%
  140        373      0%         0%    845          0%
  150        316      0%         0%    890          0%
  160        386      0%         0%    806          0%
  170        375      0%         0%    857          0%
  Rewarded replies. declines = rewarded declines (no-call tasks); of them,
  <5 tok = under 5 tokens, bare JSON = a call written without the tag (a
  decline by the rule, a call on the tag-free reading). calls = rewarded
  replies to call tasks; at the cap = of them, cut off at the token cap
  (they keep the reward, as the scorer gives it).

  reward slope, last 50 steps        -0.00003 per step (over 50 steps)
  KL, mean of the last 50 steps      0.0457
  sampler gap, largest |d log p|     7.30e-01
  sampler gap, mean |d log p|        7.56e-03
  (the update's forward vs the probabilities the engine sampled with; the
  ratio uses the update's own, so it is 1 at the first inner step)
  replies cut off at the cap         1 of 21760
  replies ended at <|endoftext|>     3 of 21760
  s/step median, p95                 18.7, 28.7
  generation vs update, total s      2274, 1126
  peak memory (allocated)            27.4 GiB
  wall time                          57.8 min
```

Seed 2's RL log, every 10 steps, from the same [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), with the columns as above:

<!-- RECEIPT: r4a-rl2 -->
```text
  step  reward  mixed      KL   r min   r max  clip    c+   c-
  --------------------------------------------------------------
  10     0.590    41%  0.0006  1.0000  1.0000  0.0%   89%  85%
  20     0.669    58%  0.0184  1.0000  1.0000  0.0%   53%  14%
  30     0.770    41%  0.0122  1.0000  1.0000  0.0%   83%  28%
  40     0.812    35%  0.0293  1.0000  1.0000  0.0%   78%  13%
  50     0.852    28%  0.0483  1.0000  1.0000  0.0%   77%   0%
  60     0.877    19%  0.0282  1.0000  1.0000  0.0%   99%   8%
  70     0.905    23%  0.0417  1.0000  1.0000  0.0%   97%   2%
  80     0.929    11%  0.0635  1.0000  1.0000  0.0%  100%   3%
  90     0.939    14%  0.0567  1.0000  1.0000  0.0%   97%   3%
  100    0.952    12%  0.0453  1.0000  1.0000  0.0%   97%   4%
  110    0.950    12%  0.0536  1.0000  1.0000  0.0%   94%   0%
  120    0.931    11%  0.0408  1.0000  1.0000  0.0%   99%   4%
  130    0.927    12%  0.0411  1.0000  1.0000  0.0%   90%   8%
  140    0.925     9%  0.0561  1.0000  1.0000  0.0%   91%   8%
  150    0.938     9%  0.0333  1.0000  1.0000  0.0%   94%   7%
  160    0.916    14%  0.0588  1.0000  1.0000  0.0%   97%  12%
  170    0.885    19%  0.0390  1.0000  1.0000  0.0%  100%  10%
```

Seed 3's RL log, from the same [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

<!-- RECEIPT: r4a-rl3 -->
```text
  step  reward  mixed      KL   r min   r max  clip    c+   c-
  --------------------------------------------------------------
  10     0.580    51%  0.0009  1.0000  1.0000  0.0%   90%  72%
  20     0.627    49%  0.0353  1.0000  1.0000  0.0%   45%  16%
  30     0.780    44%  0.0204  1.0000  1.0000  0.0%   85%  14%
  40     0.796    42%  0.0171  1.0000  1.0000  0.0%   87%   9%
  50     0.863    28%  0.0208  1.0000  1.0000  0.0%   88%   2%
  60     0.858    27%  0.0349  1.0000  1.0000  0.0%   77%   6%
  70     0.875    24%  0.0323  1.0000  1.0000  0.0%   82%   4%
  80     0.849    17%  0.0536  1.0000  1.0000  0.0%   88%  16%
  90     0.872    19%  0.0275  1.0000  1.0000  0.0%   98%  30%
  100    0.941    17%  0.0362  1.0000  1.0000  0.0%  100%   8%
  110    0.938    16%  0.0267  1.0000  1.0000  0.0%   93%   2%
  120    0.918    19%  0.0354  1.0000  1.0000  0.0%   96%  10%
  130    0.910    14%  0.0242  1.0000  1.0000  0.0%  100%  14%
  140    0.957    13%  0.0421  1.0000  1.0000  0.0%  100%   7%
  150    0.949    10%  0.0356  1.0000  1.0000  0.0%   96%   3%
  160    0.917    12%  0.0306  1.0000  1.0000  0.0%   86%   2%
  170    0.954     9%  0.0399  1.0000  1.0000  0.0%   96%   1%
```

And seed 1's shuffle-control log, from the same [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), for the mixed share §5 quotes:

<!-- RECEIPT: r4a-control1 -->
```text
  step  reward  mixed      KL   r min   r max  clip   c+   c-
  -------------------------------------------------------------
  10     0.598    53%  0.0005  1.0000  1.0000  0.0%  89%  70%
  20     0.677    48%  0.0035  1.0000  1.0000  0.0%  61%  34%
  30     0.654    55%  0.0081  1.0000  1.0000  0.0%  59%  22%
  40     0.545    61%  0.0129  1.0000  1.0000  0.0%  46%  17%
  50     0.584    58%  0.0084  1.0000  1.0000  0.0%  46%  30%
  60     0.585    51%  0.0026  1.0000  1.0000  0.0%  77%  60%
  70     0.611    53%  0.0027  1.0000  1.0000  0.0%  78%  27%
  80     0.670    56%  0.0045  1.0000  1.0000  0.0%  71%  31%
  90     0.664    54%  0.0060  1.0000  1.0000  0.0%  66%  25%
  100    0.662    47%  0.0071  1.0000  1.0000  0.0%  63%  28%
  110    0.638    58%  0.0092  1.0000  1.0000  0.0%  61%  26%
  120    0.637    47%  0.0108  1.0000  1.0000  0.0%  64%  41%
  130    0.563    55%  0.0421  1.0000  1.0000  0.0%  57%  35%
  140    0.592    68%  0.0529  1.0000  1.0000  0.0%  70%  35%
  150    0.584    66%  0.0373  1.0000  1.0000  0.0%  53%  45%
  160    0.557    69%  0.0757  1.0000  1.0000  0.0%  71%  36%
  170    0.631    61%  0.0522  1.0000  1.0000  0.0%  53%  34%
```

Every run's cost, from [`_r4`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), with each run's price from Lambda's API at launch, as recorded in [`tinytools/runs/ledger.csv`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/ledger.csv):

<!-- RECEIPT: r4b -->
```text
  run                             hours   $/h   cost          status
  --------------------------------------------------------------------
  2026-11-25-post10-killtest       0.74  1.29  $0.96  runner kill -9
  2026-11-25-milestone1            1.22  1.99  $2.43              ok
  2026-11-25-post10-seed1          0.00  1.99  $0.00  failed: ApiErr
  2026-11-25-post10-seed1-2        2.86  1.99  $5.70              ok
  2026-11-25-post10-seed2          2.64  1.99  $5.25              ok
  2026-11-25-post10-seed3          2.64  1.99  $5.25              ok
  2026-11-25-post10-stage2-seed1   1.23  1.99  $2.44              ok
  2026-11-25-post10-stage2-seed2   1.03  1.99  $2.06              ok
  2026-11-25-post10-stage2-seed3   1.07  1.99  $2.13              ok
  seed experiments                   $16.20 of $34
  stage 2                            $6.63 of $15
  total                              $26.22 over 13.44 h
```

The three seed experiments cost \\$5.70, \\$5.25 and \\$5.25, and stage 2's three runs \\$2.44, \\$2.06 and \\$2.13. The other rows are everything else this post ran: Milestone 1, a test that a rented machine shuts itself down when the laptop that launched it stops answering (\\$0.96, on a cheaper A10 GPU), and seed 1's first launch, refused for lack of capacity at no cost. Each row's hours and cost are rounded from the ledger while the total adds the unrounded hours, so the hours column, added up, comes out a hundredth under the total's 13.44; the same rounding puts 2.86 hours at \\$1.99 a cent under seed 1's \\$5.70.

</details>

#### §6: the full comparisons and the counts {#the-counts}

<details markdown="1">
<summary>Show §6's printouts</summary>

All of these are from [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). In the comparison tables, each row is a difference in points on the seed means. `hw` is the interval's **half-width**, half its length, `pairs` are the three seed pairs' own differences, and `claim` marks a row that passes the rule. The `c+ near` and `c- near` rows are the call rates on the operation-verb fits items and on the near misses, and the `1t` rows are the whole one-tool test. Seed pairs printed +0 or −0 round to zero: −0 is just below it, and +0 is either just above it or exactly 0, which has no sign. That decides the sign rule: `c+ on R` against the start is a claim because seed 2's pair, printed +0, is just above zero, and `c+ near` isn't because seed 3's, printed −0, is just below it.

RL against the start, from [`_r5b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5b-rl-start -->
```text
  Points; paired by item over seed means; pairs = each seed pair's own
  difference; claim = interval off 0 and every pair's sign agrees.

  RL - start:
  primary, quantity    diff    95% interval   hw        pairs  claim
  --------------------------------------------------------------------
  1 ours call right    +8.8   [+7.1, +10.7]  1.8     +8 +9 +9  claim
  2 ours no-fit decl  +95.3  [+92.8, +97.5]  2.3  +97 +98 +91  claim
  3 D_R               +83.4  [+79.8, +86.9]  3.6  +79 +89 +83  claim
  3 c+ on R            +3.9    [+2.6, +5.2]  1.3    +11 +0 +1  claim
  3 c- on R           -79.5  [-82.7, -76.1]  3.3  -68 -88 -82  claim
  3 R no-fit decl     +80.9  [+77.7, +83.8]  3.1  +68 +89 +85  claim
  3 D_near            +85.3  [+81.8, +88.6]  3.4  +79 +91 +86  claim
  3 c+ near            +3.6    [+2.2, +5.1]  1.5    +11 +0 -0      -
  3 c- near           -81.6  [-84.7, -78.5]  3.1  -68 -91 -86  claim
  3 1t D              +78.9  [+75.7, +82.1]  3.2  +70 +85 +82  claim
  3 1t c+              +3.1    [+1.9, +4.3]  1.2     +8 -0 +1      -
  3 1t c-             -75.9  [-78.8, -72.9]  3.0  -62 -85 -81  claim
  4 BFCL c+ s+p       +66.9  [+63.8, +69.9]  3.1  +71 +74 +56  claim
  4 BFCL c- irr        +3.5    [+1.5, +5.7]  2.1     +4 +5 +2  claim
  4 BFCL D            +63.4  [+59.6, +67.0]  3.7  +67 +69 +54  claim
```

The shuffle control against the start, then RL against the control, from the same [`_r5b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5b-control -->
```text
  control - start:
  primary, quantity   diff  95% interval   hw      pairs  claim
  ---------------------------------------------------------------
  1 ours call right   -1.2  [-2.1, -0.4]  0.8   -1 -2 -0  claim
  2 ours no-fit decl  +0.0  [+0.0, +0.0]  0.0   +0 +0 +0      -
  3 D_R               -2.8  [-4.5, -1.2]  1.6   -7 +1 -3      -
  3 c+ on R           -3.0  [-4.1, -2.0]  1.0  -11 +2 +0      -
  3 c- on R           -0.2  [-1.6, +1.1]  1.3   -4 +1 +3      -
  3 R no-fit decl     +0.3  [-1.1, +1.6]  1.3   +5 -1 -3      -
  3 D_near            -3.1  [-5.1, -1.1]  2.0   -6 -0 -4  claim
  3 c+ near           -3.5  [-4.7, -2.3]  1.2  -12 +2 +0      -
  3 c- near           -0.4  [-2.1, +1.3]  1.7   -7 +2 +4      -
  3 1t D              -1.9  [-3.5, -0.4]  1.5   -5 +0 -1      -
  3 1t c+             -2.1  [-3.0, -1.3]  0.8   -8 +1 +0      -
  3 1t c-             -0.2  [-1.5, +1.1]  1.3   -3 +1 +2      -
  4 BFCL c+ s+p       +6.5  [+5.2, +8.0]  1.4  -3 +4 +19      -
  4 BFCL c- irr       +0.0  [+0.0, +0.0]  0.0   +0 +0 +0      -
  4 BFCL D            +6.5  [+5.2, +8.0]  1.4  -3 +4 +19      -

  RL - control:
  primary, quantity    diff    95% interval   hw        pairs  claim
  --------------------------------------------------------------------
  1 ours call right   +10.1   [+8.3, +12.0]  1.8   +9 +12 +10  claim
  2 ours no-fit decl  +95.3  [+92.8, +97.5]  2.3  +97 +98 +91  claim
  3 D_R               +86.2  [+82.8, +89.6]  3.4  +85 +88 +86  claim
  3 c+ on R            +6.9    [+5.6, +8.4]  1.4    +22 -2 +1      -
  3 c- on R           -79.3  [-82.4, -76.1]  3.2  -64 -89 -85  claim
  3 R no-fit decl     +80.6  [+77.6, +83.5]  2.9  +63 +90 +88  claim
  3 D_near            +88.3  [+85.2, +91.4]  3.1  +85 +91 +89  claim
  3 c+ near            +7.1    [+5.6, +8.7]  1.5    +23 -2 -0      -
  3 c- near           -81.2  [-83.8, -78.6]  2.6  -61 -93 -90  claim
  3 1t D              +80.9  [+77.7, +83.9]  3.1  +74 +85 +84  claim
  3 1t c+              +5.2    [+3.9, +6.5]  1.3    +16 -1 +1      -
  3 1t c-             -75.7  [-78.5, -72.7]  2.9  -59 -86 -83  claim
  4 BFCL c+ s+p       +60.4  [+57.4, +63.3]  2.9  +74 +71 +36  claim
  4 BFCL c- irr        +3.5    [+1.5, +5.7]  2.1     +4 +5 +2  claim
  4 BFCL D            +56.8  [+53.2, +60.4]  3.6  +70 +66 +34  claim
```

The verdict's quantities for each arm, beside the five rules from [§2](#shortcut-rules), from [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5c -->
```text
  arm or rule           c+    c-      D   c+ R   c- R    D_R  D_near
  --------------------------------------------------------------------
  start               95.8  79.7  +16.1   94.7   85.0   +9.7    +6.9
  RL                  98.9   3.8  +95.1   98.6    5.5  +93.1   +92.2
  control             93.7  79.5  +14.2   91.6   84.8   +6.9    +3.9
  SFT-same            99.9   0.5  +99.4   99.9    0.6  +99.3   +99.5
  verb only           64.6  45.4  +19.2   42.1   42.1   +0.0    +0.1
  job identity       100.0  75.0  +25.0  100.0  100.0   +0.0    +0.0
  domain identity    100.0  50.0  +50.0  100.0   58.5  +41.5    +0.0
  tool-name overlap   55.8  21.4  +34.4   60.0   25.1  +35.0   +24.6
  call iff tricky     12.4   1.6  +10.8    6.0    4.1   +1.9    +0.0
  Ours one-tool, points, seed means. c+ / c- = call rate where a call is /
  isn't needed; D = c+ - c-; R = the reading-required subset, per job;
  D_near = operation-verb fits vs near misses, per family. Rows below the
  arms score a rule as if it were a model: verb only, job identity and
  domain identity are the shortcut controls (domain identity's D_R is the
  verdict's bar); tool-name overlap is descriptive; call iff tricky checks
  R's phrasing.
  the bar (domain identity's D_R)    +41.5
```

The start's $$D_R$$ and $$D_{\text{near}}$$ are near 0 because it calls on most one-tool items whatever they are: 95.8% of the fits items and 79.7% of the doesn't-fit ones. Domain identity calls on 100% of $$R$$'s fits items and, averaged over the jobs, on 58.5% of $$R$$'s doesn't-fit items (the near misses), and 100 − 58.5 = 41.5, the bar.

The 73 repeated test items left out, from [`_sensitivity`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5c-sensitivity -->
```text
  one-tool items left out            73 of 1000
  quantity  start     RL  RL - start    95% interval
  ----------------------------------------------------
  D_R        +9.1  +92.8       +83.7  [+80.1, +87.3]
  D_near     +6.6  +92.1       +85.4  [+81.8, +88.8]
  A test item whose job, values (a date counted once however written) and
  offered tool all occur in one-tool train has the same right answer
  there, so memorizing it could only inflate D_R and D_near; these rows
  leave such items out.
```

Each operation family on its own, from [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5c-families -->
```text
  family (D_near)        n+  n-  start c+/c-  RL c+/c-
  ------------------------------------------------------
  update_calendar_event  18  18        63/96      96/0
  get_calendar_event     18  18       100/76    100/24
  share_document         18  18       100/72     100/0
  factor_polynomial      18  18        96/85     100/0
  cancel_calendar_event  18  18        89/85      93/2
  update_contact         18  18      100/100      93/0
  delete_document        18  17        98/75     100/0
  integrate              18  18       100/91     100/0
  differentiate          18  17       100/94     100/0
  create_document        17  18       100/78     100/4
  delete_contact         17  18        84/91     100/0
  create_calendar_event  18  18       100/91    100/31
  add_contact            18  18      100/100    100/30
  rename_document        18  18      100/100     100/0
  families with c+ <= c-             start 5 of 14, RL 0 of 14
```

The BFCL levels, from the same [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5c-bfcl -->
```text
  BFCL (transfer)     c+ simple+par  c- irrelevance      D
  ----------------------------------------------------------
  start                        10.1             0.0  +10.1
  RL                           77.0             3.5  +73.5
  control                      16.7             0.0  +16.7
  SFT-same                     98.3            23.8  +74.6
  untrained Instruct           99.8            31.9  +67.9
  one-tool rerun               89.6             5.7  +83.9
  BFCL: c+ = calls on the one-function call items (simple + parallel), c-
  = calls on irrelevance; transfer, no verdict. References from post 9's
  saved replies on the same items: untrained Instruct (greedy), the one-
  tool rerun (seeds 1-3).
```

What each arm's replies turned into, by outcome, from [`_r5d`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5d -->
```text
  Ours, call tasks: replies, seed mean, strict/tag-free
  outcome                  start       RL  control  SFT-same
  ------------------------------------------------------------
  no call                    0/0      6/6      0/0       1/1
  unparseable                0/0      0/0      1/1       0/0
  wrong function           31/31      5/5    33/33       1/1
  wrong number of calls      1/1      0/0      1/1       0/0
  wrong arguments          75/75    26/26    82/82     21/21
  right                  693/693  763/763  683/683   778/778

  BFCL, pooled: replies, seed mean, strict/tag-free
  outcome                  start       RL  control  SFT-same
  ------------------------------------------------------------
  no call                556/556  136/136  510/510       9/9
  unparseable                1/1      2/2      1/1       3/3
  wrong function             9/9      9/9      8/8     34/34
  wrong number of calls      5/5    13/13      5/5     40/40
  wrong arguments          39/39    94/94    46/46   168/168
  right                  290/290  646/646  330/330   646/646
  declined               216/216  208/208  216/216   165/165
  called anyway              0/0      8/8      0/0     51/51
```

Each cell is the seed mean of replies with that outcome, under the strict reading and then the tag-free one. The two agree on every row, so rewarding only calls inside the tags cost nothing in calls written without them.

Primary 5, RL against SFT on the same prompts, from [`_r5b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5b-sftsame -->
```text
  RL - SFT-same:
  primary, quantity    diff    95% interval   hw        pairs     reading
  ------------------------------------------------------------------------
  1 ours call right    -1.8    [-2.6, -1.1]  0.8     -2 -3 -1      descr.
  2 ours no-fit decl   -4.3    [-6.8, -2.3]  2.2     -3 -2 -8      differ
  3 D_R                -6.2    [-8.5, -4.0]  2.3     -4 -8 -7      differ
  3 c+ on R            -1.3    [-2.1, -0.6]  0.8     -0 -4 +0        both
  3 c- on R            +4.9    [+2.9, +7.1]  2.1     +4 +4 +7      differ
  3 R no-fit decl      -4.5    [-6.5, -2.8]  1.9     -3 -4 -6      descr.
  3 D_near             -7.3    [-9.8, -4.9]  2.4     -5 -8 -9      differ
  3 c+ near            -1.2    [-2.1, -0.4]  0.9     +0 -4 +0        both
  3 c- near            +6.1    [+4.0, +8.5]  2.2     +5 +5 +9      differ
  3 1t D               -4.3    [-6.0, -2.8]  1.6     -3 -5 -5      descr.
  3 1t c+              -1.1    [-1.7, -0.5]  0.6     -0 -3 +0      descr.
  3 1t c-              +3.3    [+1.9, +4.9]  1.5     +2 +3 +5      descr.
  4 BFCL c+ s+p       -21.3  [-24.1, -18.6]  2.7  -22 -11 -31      differ
  4 BFCL c- irr       -20.2  [-25.2, -15.6]  4.8  -20 -16 -25      differ
  4 BFCL D             -1.1    [-6.5, +4.5]  5.5     -2 +6 -7  can't tell
  Primary 5 (RL - SFT-same), reading at M = 5 points: match = interval
  inside +/- 5; differ = interval off 0; both = both hold; can't tell =
  neither. hw = the interval's half-width. Read on rows 2 and 4, and on
  primary 3's D_R, D_near and their c+ and c- (R, near-miss pairs)
  separately, as fixed in advance. The rows marked descr. (row 1,
  declining on R, the whole one-tool test) are description only.
```

The interval half-widths, the `hw` column, are 2.3 points on $$D_R$$ and 2.4 on $$D_{\text{near}}$$, and between 0.6 and 5.5 across all the rows of this comparison. In the outcome table, 51 of SFT on the same prompts' 216 irrelevance replies call anyway, against RL's 8.

The counts behind every difference, per arm and seed: right on the items that need a call, declined on the ones that don't (`1t` is the one-tool test), from [`_r5a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r5a -->
```text
  start:
  category                  N  seed 1  seed 2  seed 3
  -----------------------------------------------------
  choose+fill             600     562     550     562
  tricky arguments        200     140     130     134
  no tool fits            200       1       0       1
  1t plain                250     205     216     217
  1t operation verb       250     218     236     247
  1t cross-domain         250     111      50      55
  1t near miss            250      67       9      13
  BFCL simple             360      13      46      27
  BFCL multiple           180     126     121     127
  BFCL parallel           180      16      17      22
  BFCL parallel_multiple  180     112     118     126
  BFCL irrelevance        216     216     216     216

  RL:
  category                  N  seed 1  seed 2  seed 3
  -----------------------------------------------------
  choose+fill             600     589     590     598
  tricky arguments        200     173     166     174
  no tool fits            200     195     196     183
  1t plain                250     239     235     240
  1t operation verb       250     248     239     249
  1t cross-domain         250     249     248     245
  1t near miss            250     237     236     228
  BFCL simple             360     281     296     232
  BFCL multiple           180     162     161     160
  BFCL parallel           180      67     101      70
  BFCL parallel_multiple  180     132     139     138
  BFCL irrelevance        216     208     205     212

  control:
  category                  N  seed 1  seed 2  seed 3
  -----------------------------------------------------
  choose+fill             600     555     544     559
  tricky arguments        200     136     120     134
  no tool fits            200       1       0       1
  1t plain                250     203     216     213
  1t operation verb       250     189     231     247
  1t cross-domain         250     109      51      56
  1t near miss            250      84       4       4
  BFCL simple             360       7      56      90
  BFCL multiple           180     114     137     144
  BFCL parallel           180       7      23      47
  BFCL parallel_multiple  180     106     129     131
  BFCL irrelevance        216     216     216     216

  SFT-same:
  category                  N  seed 1  seed 2  seed 3
  -----------------------------------------------------
  choose+fill             600     599     598     599
  tricky arguments        200     175     183     179
  no tool fits            200     200     200     200
  1t plain                250     243     241     242
  1t operation verb       250     250     248     249
  1t cross-domain         250     249     249     247
  1t near miss            250     249     248     250
  BFCL simple             360     290     277     291
  BFCL multiple           180     157     153     157
  BFCL parallel           180     108     103      99
  BFCL parallel_multiple  180     103      98     101
  BFCL irrelevance        216     165     170     159

  Seed means, % of N (the rows above pooled):
  level                     N  start    RL  control  SFT-same
  -------------------------------------------------------------
  ours, call right        800   86.6  95.4     85.3      97.2
  ours, no fit, declined  200    0.3  95.7      0.3     100.0
  one tool, fits, right   500   89.3  96.7     86.6      98.2
  declines failing the reward rule   0 of 7141 (all arms, seeds, sets)
```

The last line is there because the held-out sets count a reply as declined by post 9's test, no `<tool_call>` tag, not by [§1](#what-a-decline-must-look-like)'s full rule, which also wants the reply non-empty and ended at `<|im_end|>` before the cap. It counts the held-out declines that fail §1's rule, and there are none, so on these scorings the two definitions agree. BFCL's rows don't record how a reply ended, so there it can only catch declines that are empty or ran into the cap.

</details>

#### §7: the rule and stage 2's differences {#checks-stage-two}

<details markdown="1">
<summary>Show §7's printouts</summary>

The rule that picked stage 2's change, from [`_r7a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r7a -->
```text
  expected informative fits groups   228 (thin if under 200)
  primary 5 rows read (one-tool)     c+ on R, c- on R, c+ near, c- near
    of them can't tell               none
    can't tell, rows not read        none
  KL fp32, last 50 steps (RL mean)   0.0411 (low if under 0.01)
  KL as logged by training, not used 0.0419
  KL fp32 per RL seed                1: 0.0413, 2: 0.0441, 3: 0.0379
  KL fp32: grpo-kl32, exact KL(RL || start) per reply token over each RL
  seed's last 50 steps, recomputed in float32 (kl32.json). The logged KL
  is training's own k3 in its dtype: with |B| ~ 1e-5 the bf16 logged KL
  reads about the same whatever the movement (measured separately, on the
  Mac in bf16); not usable for rule 4.
  fired                              5: nothing above (read the tool, or
                                     kept the habit with fp32 KL at or
                                     above 0.01) -> G = 16 vs 8 (default)
  stage-2 design                     g16
  written to                         outputs/grpo/stage2-design.txt
```

Each setting's levels, main RL's and stage 2's, per seed, from [`_r7b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- RECEIPT: r7b-levels -->
```text
  Levels, points: seed means and each seed (c+ / c- = call rates where a
  call is / isn't needed; D = c+ - c-; rows as r5b names them).

  RL, levels:
  level                 N   mean  seed 1  seed 2  seed 3
  --------------------------------------------------------
  1 ours call right   800   95.4    95.2    94.5    96.5
  2 ours no-fit decl  200   95.7    97.5    98.0    91.5
  1t fits right       500   96.7    97.4    94.8    97.8
  3 D_R               875  +93.1   +96.0   +91.6   +91.6
  3 c+ on R           875   98.6    99.8    96.3    99.7
  3 c- on R           875    5.5     3.7     4.7     8.1
  3 D_near            500  +92.2   +94.8   +90.9   +90.9
  3 c+ near           500   98.7   100.0    96.4    99.6
  3 c- near           500    6.5     5.2     5.6     8.7
  4 BFCL c+ s+p       756   77.0    77.0    88.0    66.1
  4 BFCL c- irr       756    3.5     3.7     5.1     1.9
  4 BFCL D            756  +73.5   +73.3   +82.9   +64.3

  G=16, levels:
  level                 N   mean  seed 1  seed 2  seed 3
  --------------------------------------------------------
  1 ours call right   800   95.5    94.5    96.2    95.9
  2 ours no-fit decl  200   94.2    96.5    94.0    92.0
  1t fits right       500   97.4    97.4    97.0    97.8
  3 D_R               875  +87.9   +86.4   +89.5   +88.0
  3 c+ on R           875   99.8    99.8    99.7   100.0
  3 c- on R           875   11.9    13.4    10.2    12.0
  3 D_near            500  +86.0   +80.1   +86.9   +90.9
  3 c+ near           500  100.0   100.0   100.0   100.0
  3 c- near           500   14.0    19.9    13.1     9.1
  4 BFCL c+ s+p       756   90.7    95.6    85.4    91.1
  4 BFCL c- irr       756    6.5     8.3     4.6     6.5
  4 BFCL D            756  +84.2   +87.2   +80.7   +84.6
```

Stage 2 against main RL, every row, from the same [`_r7b`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). Each difference is paired by item over the unrounded values, so it can differ by 0.1 from the difference of the rounded levels above:

<!-- RECEIPT: r7b-diff -->
```text
  G=16 - RL:
  primary, quantity    diff    95% interval   hw       pairs  claim
  -------------------------------------------------------------------
  1 ours call right    +0.1    [-0.5, +0.7]  0.6    -1 +2 -1      -
  2 ours no-fit decl   -1.5    [-3.2, +0.0]  1.6    -1 -4 +1      -
  3 D_R                -5.1    [-7.2, -3.2]  2.0   -10 -2 -4  claim
  3 c+ on R            +1.2    [+0.6, +2.0]  0.7    +0 +3 +0  claim
  3 c- on R            +6.4    [+4.6, +8.3]  1.8   +10 +5 +4  claim
  3 R no-fit decl      -5.9    [-7.6, -4.2]  1.7   -10 -6 -2  claim
  3 D_near             -6.2    [-8.6, -4.0]  2.3   -15 -4 +0      -
  3 c+ near            +1.3    [+0.5, +2.2]  0.9    +0 +4 +0      -
  3 c- near            +7.6    [+5.5, +9.8]  2.2   +15 +8 +0  claim
  3 1t D               -3.7    [-5.2, -2.3]  1.4    -8 -2 -1  claim
  3 1t c+              +0.8    [+0.2, +1.5]  0.6    +0 +2 +0      -
  3 1t c-              +4.5    [+3.3, +5.9]  1.3    +8 +4 +1  claim
  4 BFCL c+ s+p       +13.6  [+11.8, +15.6]  1.9  +19 -3 +25      -
  4 BFCL c- irr        +2.9    [+1.5, +4.5]  1.5    +5 -0 +5      -
  4 BFCL D            +10.7   [+8.2, +13.2]  2.5  +14 -2 +20      -
  Points; paired by item over seed means; pairs = each seed pair's own
  difference; claim = interval off 0 and every pair's sign agrees, read
  only with seeds 1-3.
```

On the near misses, $$c_+$$ rose 1.3 points, but that row isn't a claim: in seed 1 both settings called on every near-miss item where the tool fits, so that pair is exactly 0 and has no sign. Declining on $$R$$'s doesn't-fit items fell 5.9 points, and on the whole one-tool test $$c_-$$ rose 4.5.

</details>

---

### Appendix: all notation {#appendix-all-notation}

The terms this post leans on; anything not listed is defined where it first appears. [Post 9's appendix](/posts/llm-architectures-teaching-tool-calls/#appendix-all-notation) covers tool calls and their checks, and [post 8's](/posts/llm-architectures-learning-from-rewards/#appendix-all-notation) covers GRPO.

<!-- TABLE CHECKED: r1c-settings,r7a,r2c-gate,r2a-kinds,r2a-shortcuts,r5c,r5b-sftsame,r5c-verdict -->

| Term | Means | In this post |
| --- | --- | --- |
| rollout | one sampled reply to a training prompt | 8 per prompt |
| group, $$G$$ | the replies sampled for one prompt, compared with each other | 8; 16 in stage 2 |
| mixed group | a group with some right and some wrong replies | the only kind the reward learns from |
| advantage $$\hat A_i$$ | a reply's reward minus its group's mean, over the group's spread | §1 |
| probability ratio | a token's probability under the model being trained over its probability under the model that sampled the reply | 1 throughout, §5 |
| clip | PPO's cap: no further push on a token once its ratio has moved more than 0.2 from 1 in the pushed direction | never acts here |
| inner steps | gradient steps on one batch of sampled replies before sampling again | 1 |
| LoRA rank, alpha | the inner width of the adapter's two small matrices; alpha scales its update by alpha / rank | 16, 32 |
| temperature $$T$$ | divides the model's scores before sampling; at 1 it samples from its own probabilities | 1 |
| strict, tag-free reading | a call counts only between `<tool_call>` tags; a call's bare JSON counts too | the reward is strict |
| decline | a non-empty reply with no `<tool_call>` tag that ends at the end-of-turn token before the cap | §1 |
| merged adapter | an adapter's weights added into the model's own, so it runs as a plain model | the start |
| reference model | the frozen model the KL term is measured against | the merged start |
| start | the checkpoint RL starts from | base + SFT, one per SFT seed |
| start A, start B | the printouts' names: base + SFT; the fallback, the instruct model after SFT | A ran |
| cold start | ToolRL's term: RL straight from the instruct model, with no SFT first | What others found |
| job | the tool that would do what a request asks; a doesn't-fit request still has one | §2 |
| app (domain) | the group a job belongs to: calendar, contacts, documents, math, or a distractor's own | §2 |
| train-sample | a fixed, seeded sample of the train split, which Milestone 1 measures the start on | §2 |
| informative group | a mixed group; the gate counts how many the run can expect on one-tool fits tasks | §3, gate at 200 |
| Milestone 1 | the short run that checks the start and sets the learning rate and steps | §3 |
| fits, doesn't fit | on a one-tool task: a call to the offered tool is right; declining is right | §2 |
| plain, operation verb | fits items with post 9's five tools; with one of the 14 operation tools, asking for its operation | §2 |
| cross-domain, near miss | doesn't-fit items offering a tool from another app; from the same app, another operation | §2 |
| operation family | one of the 14 operation tools, with its fits and near-miss items | §2 |
| reading-required subset $$R$$ | doesn't-fit items whose job is a tool that runs but wasn't offered, with fits items of the same jobs | 375 + 500 on test |
| $$c_+$$, $$c_-$$ | call rate where a call is needed; where it isn't | §2 |
| discrimination $$D$$ | $$c_+ - c_-$$ | whole test, descriptive |
| $$D_R$$, $$D_{\text{near}}$$ | $$D$$ on $$R$$, averaged over jobs; operation-verb fits against near misses, averaged over families | the two verdict levels |
| verb only | the shortcut rule that declines on a delete, change, share or symbolic-math word in the request, without reading the tool | §2 |
| shortcut rule | a fixed rule scored as if it were a model: three never read the tool (or never its operation), one reads only the tool's name, one checks phrasing | §2 |
| domain-identity bar | domain identity's $$D_R$$, the bar the tool level must clear | +41.5 |
| flipping the rule | replacing "with one tool, don't call" by "with one tool, call" | Intro; verdict 3 in §4 |
| arm | one of the four models scored: the start, RL, the shuffle control, SFT on the same prompts | §4 |
| shuffle control | the same loop with each group's rewards shuffled among its replies | §4 |
| SFT on the same prompts | SFT on exactly RL's prompts, with the reference answers | §4 |
| primary comparison | one of the five comparisons fixed before the runs; only these make claims | §4, numbered 1-5 in §6 |
| seed experiment | one seed's three runs: RL, the shuffle control and SFT on the same prompts, all from SFT seed $$N$$ | three of them |
| stage 2 | the one change to the recipe tried after the main runs, picked by a rule fixed before them | §7 |
| verdicts | read the tool; reads the app, not the operation; flipped the rule; kept the habit; inconclusive (the first that holds) | §4 |
| greedy | each reply is the model's single most likely continuation, token by token | every held-out score |
| half-width | half an interval's length | `hw` in §6 |
| bfloat16 (bf16) | a 16-bit number format, the one training runs in; it keeps far fewer digits than 32-bit floats | §5 |
| equivalence margin $$M$$, guard $$X$$ | "matches" if the interval lies within ±$$M$$; declining on $$R$$ may fall by at most $$X$$ | 5 and 5 |

---

### References

- Qian et al., [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958) (NeurIPS 2025; arXiv v1) — cold-start against SFT-initialized GRPO, cited in the introduction. §4.3: "this setup still underperforms compared to cold start GRPO. We hypothesize that SFT initialization leads to memorization and overfitting", and "PPO benefits from SFT initialization ... whereas GRPO performs better when trained from scratch". Table 1, irrelevance, Qwen2.5-1.5B: 56.44 from a cold start, 58.63 after SFT on 400 rows (the reversal). Appendix B: the 400 SFT rows "differ in content" from the RL data and include "a <think> field ... distilled from Deepseek-R1"; Table 8: 4 rollouts, "KL Loss Used False". The memorization cause is their hypothesis.
- Zhang et al., [Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning](https://arxiv.org/abs/2505.00024) (ICLR 2026; arXiv v2) — cited in the introduction and §4. §4.3, Equation 5: the reward is 1 only if the reply "contains both <think>...</think> and <tool_call>...</tool_call> tags" and the call "exactly matches the ground-truth call ... in both tool name and all argument key-value pairs", with no path for declining. §5.3.1: "performance improvements from post-training are limited for smaller models (0.5B and 1.5B)". §5.3.2, Table 3: "we do not observe improved performance under equal data budgets ... (83.17% vs. 83.24%)" for SFT followed by RL against RL alone (model size not stated there). Table 4 and Finding 3: without the reasoning format, 76.24 against 80.38 on BFCL's live items; "Binary rewards lead to superior performance compared to fine-grained rewards".
- Chu et al., [SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training](https://arxiv.org/abs/2501.17161) (ICML 2025; arXiv v2) — cited in the introduction. Llama-3.2-Vision-11B trained with PPO on card arithmetic (GeneralPoints) and navigation (V-IRL), both RL and SFT from an SFT start. §6: "RL is unable to recover out-of-distribution performance when starting from such a checkpoint", about an overly tuned SFT checkpoint; §5.4: "SFT is necessary for RL training when the backbone model does not follow instructions".
- Patil et al., [The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models](https://proceedings.mlr.press/v267/patil25a.html) (ICML 2025, PMLR 267) — cited in §2. App. C.2: "Irrelevance (I): Single or multiple available tools, but no function invocation is expected". App. B: irrelevance items built by Function Parameter Removal, "This will be used in the irrelevance category". The one-function count is from `bfcl-eval` 2025.12.17's data files, printed in §2, not from the paper.
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (ICML 2026; quotes from arXiv v2) — cited in §4 as a relative of the shuffle control. Their random reward is drawn independently per answer ("randomly assigned independently of the model rollouts", Appendix B), with no KL term; with a single gradient update per rollout, random rewards "fail to yield consistent performance" (§4).
- Yuan et al., [Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825) (arXiv v2) — rejection-sampling fine-tuning, cited in §4 to say why SFT on the same prompts isn't it. §3.3: the SFT model samples 100 reasoning paths per question at temperature 0.7, the distinct correct ones are added to the original data, and the result is fine-tuned "on pre-trained LLM".
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (NeurIPS 2025; arXiv v5) — cited in What's next. §3.1: "RLVR increases the likelihood of sampling correct responses at low k, but narrows the model's overall coverage"; §4.1: "RLVR mainly sharpens the distribution within the base model's prior rather than expanding beyond it"; measured at k = 128 to 1,024 (§2.2).
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (2024) — GRPO (§4.1), the objective post 8 implemented and this post reuses, with $$\beta = 0.04$$ and "a single update following each exploration stage" (§4.2).
- Yu et al., [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) (NeurIPS 2025) — "A zero advantage results in zero policy gradients" (§3.2, said of GRPO's advantage term; DAPO's own loss drops the KL term, §2.3); with the KL term on, an all-equal group gets no push from the reward only (this post's §1).
- Liu et al., [ToolACE: Winning the Points of LLM Function Calling](https://arxiv.org/abs/2409.00920) (ICLR 2025) — the SFT data behind the start, from post 9.
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) (2024) — the model family.

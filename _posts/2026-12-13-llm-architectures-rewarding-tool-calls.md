---
title: "LLM Architecture Refresh [10]: Rewarding Tool Calls"
date: 2026-12-13 09:00:00 -0800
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

For Qwen2.5-1.5B-Instruct, the chat-tuned version of the same model, post 9 traced the one-function habit to the training set. <mark class="hl hl-insight" id="hl-9e0994" markdown="span">Every training row that offered a single tool was a row where the assistant didn't call, and leaving those rows out raised right answers on BFCL's one-function call items by 43.6 points ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#the-one-tool-rerun)).</mark> I didn't repeat that experiment with the base model, so I can't say whether the same training data explains its habit.

<mark class="hl hl-takeaway" id="hl-fb436e" markdown="span">Still, the results raised a question: could RL teach the model to judge whether a tool fits the request, instead of deciding by how many tools are offered? A reward could raise the score on BFCL's `simple` items in two ways. In the first, the model looks at the one tool it's offered, its name and its description, and works out from them what the tool does. If that's what the user asked for, it calls the tool, and if it isn't, it declines. That's what I mean by **read the tool**. In the second, it still decides by how many tools are offered and only turns its habit around: where it used to make no call whenever it was offered one tool, it now always calls. I'll call this **flip the rule**. That also gets `simple` right, since every `simple` item needs a call, but it gets every one-tool item that should be declined wrong. Both look like progress on the items that need a call. Telling them apart needs prompts that offer one tool where the right answer is sometimes a call and sometimes not, and a way to be sure the model couldn't have found the answer without reading what the tool does ([§2](#the-task-set)).</mark>

### Why start from the base model after SFT? {#why-this-start}

RL needs something to learn from. With GRPO, each prompt gets a **group** of sampled replies, and the reward teaches only on a **mixed group**, one where some replies are right and some wrong. When all eight are right, or all eight wrong, there's no difference between them to learn from.

Sampled eight times on each of 400 training tasks that need a call, the base model after SFT gave a mixed group on 42.5%, 49.3% and 43.0% of them across its three runs. The instruct model after SFT gave one on 31.5%, 31.8% and 27.0% ([post 9 §6](/posts/llm-architectures-teaching-tool-calls/#ready-for-rl)). Post 9 counted the base model's calls with or without their `<tool_call>` tags, since untrained it sometimes left them off, and the instruct model's only between the tags. After SFT the two ways of counting give these same shares for both models, so the comparison is like for like ([How the reward works](#what-a-decline-must-look-like) has the two readings).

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

So the start learned tool calling from ToolACE, and everything this post trains it further on is new to it. Each RL step draws 16 prompts from the train splits at fixed weights per kind of task ([§3](#what-each-step-trains-on)), so a run sees 2,720 prompts, each at most once: about 408 of the 1,000 one-tool items where the tool fits, about as many of the 1,000 where it doesn't, and the rest from post 9's tasks, a different subset for each seed. RL gets only the prompt. The reward runs the call in each reply and the reference call on the same tools and data and compares what they do, or, where no tool fits, checks that the reply declines ([How the reward works](#what-a-decline-must-look-like)). SFT on the same prompts trains on exactly those 2,720, with the reference answers written out.

Our tasks and our one-tool test both come from my own task generator, but they ask different questions:

<!-- TABLE CHECKED: r2a-kinds,r5a -->

| | **Our tasks** (from post 9) | **Our one-tool test** (new in this post) |
|---|---|---|
| tools offered per item | 3 to 5 | exactly 1 |
| the 1,000 test items | 600 choose+fill and 200 tricky arguments, which need a call; 200 where no tool fits | 500 where the one tool fits; 500 where it doesn't, 250 of them near misses |
| the question | can the model pick the right tool, fill its arguments, and decline when none fits? | offered one tool, does the model read what it does, and call only when it does the job? |
| why it's here | the same test as post 9, so the start and every arm are scored as post 9 scored them | post 9's tasks always offer 3 to 5 tools, so a habit about prompts with one tool can't show on them ([§2](#the-task-set)) |

Two of those tests carry the one-tool question, and they don't measure the same thing. **Our one-tool test** is 1,000 held-out items, each offering a single tool, 500 where that tool fits and 500 where it doesn't. **BFCL** is never trained on, and its one-function items are 540 that need a call and 216 irrelevance items. The start errs in opposite directions on the two. On our one-tool test it calls too often: on 458 to 492 of the 500 items where the tool fits, and also on 322 to 441 of the 500 where it doesn't. On BFCL it calls too rarely, on 10.1% of the one-function items that need a call. So post 9's one-function habit shows only on BFCL, and whether RL reads the tool is answered on our test, where the start's problem is calling too much ([§3](#the-start)).

### What I found {#the-short-version}

**1. RL learned when to call a tool, and when not to.** <mark class="hl hl-takeaway" id="hl-3cd298" markdown="span">The biggest improvement was in **discrimination**: the call rate where the offered tool fits minus the call rate where it doesn't, in percentage points.</mark> I measured it on the items where the model has to read the tool to make the right decision.

<mark class="hl hl-takeaway" id="hl-14763d" markdown="span">On our one-tool test, discrimination jumped from the start's +9.7 to +93.1, with a 95% confidence interval of +90.8 to +95.2. I estimated this interval by resampling the test items 10,000 times ([§4](#seeds)), so it captures the uncertainty from which test items happened to be drawn.</mark> I measured variation across training runs separately, with three seeds.

<mark class="hl hl-takeaway" id="hl-a7db40" markdown="span">The model didn't just learn to call more often. It got much better at turning down the wrong tool.</mark> Across all 1,000 items of the one-tool test:

- where the tool fits, its call rate went from 95.8% to 98.9%;
- where the tool doesn't fit, it dropped from 79.7% to just 3.8%.

These rates cover the whole test, easy items included, so they don't subtract to the +93.1 above, which counts only the items where the model has to read the tool.

<mark class="hl hl-takeaway" id="hl-3a6742" markdown="span">The improvement held on near misses too, where the tool belongs to the right app but does the wrong operation: discrimination there reached +92.2.</mark> For comparison, always calling or never calling scores 0. A shortcut I'll call **domain identity**, a rule that calls whenever the tool belongs to the request's app without reading what it does, scores +41.5 on those same items, the ones where the model has to read the tool, so RL's +93.1 means it read more than the app. On the near misses, where the app is always right, domain identity scores 0, so RL's +92.2 there means it read what the tool does ([§6](#the-verdict)).

<mark class="hl hl-takeaway" id="hl-9d4caf" markdown="span">On our tasks where no tool fits (post 9's test set, with several tools on offer), the trained model declined 195, 196 and 183 of 200 across the three seeds, against the start's 1, 0 and 1.</mark>

**2. The reward made the difference.** To check that the improvement really came from the reward, I trained the shuffle control: the same setup, with each group's rewards shuffled among its replies. It kept the training loop as it was, even how many replies in each group were rewarded, and lost only which reply earned the reward.

The result was clear: the shuffle control improved on nothing. Compared with it, RL was right on 10.1 percentage points more of our tasks that need a call, and declined on 95.3 points more of the ones where no tool fits.

The three seeds agreed on every measure I fixed before training, with one exception, the call rate where the one tool fits: there seed 2's RL called slightly less than its shuffle control, and on the near-miss items seed 3's did too ([§6](#does-the-reward-matter)).

That's strong evidence that the model improved because it learned from the reward, rather than simply from going through more training. It's a comparison with one control, though, so it doesn't show that every part of the recipe was needed, or that this reward is the best one.

**3. The improvement carried over to BFCL, with a small tradeoff.** I also tested the model on BFCL, a tool-calling benchmark it never trained on. <mark class="hl hl-takeaway" id="hl-7477f6" markdown="span">Before RL, the model called a tool on only 10.1% of BFCL's one-function items that need one. After RL, that jumped to 77.0%.</mark>

There was a tradeoff, though. On BFCL's irrelevance items, where the right move is to decline, its call rate rose from 0.0% to 3.5%, the one clear difference in the wrong direction against the shuffle control ([§6](#bfcl-transfer)).

So RL undid most of post 9's one-function habit, the model's reluctance to call on BFCL, at the price of a few calls it shouldn't make.

**4. SFT on the same prompts did better on our tests, and trained much faster.** This was the most surprising result. I compared RL with SFT on the same prompts: supervised fine-tuning from the same start, on exactly the prompts RL drew. The difference was how they learned. SFT was given the right answer to each prompt, while RL learned from rewards on its own sampled replies.

<mark class="hl hl-takeaway" id="hl-4c5476" markdown="span">On our own tests, SFT on the same prompts came out ahead of RL on every measure, and it trained far faster:</mark>

- <mark class="hl hl-takeaway" id="hl-f816fb" markdown="span">Discrimination on our one-tool test: +99.3 for SFT, against +93.1 for RL.</mark>
- <mark class="hl hl-takeaway" id="hl-496e3e" markdown="span">Declining where no tool fits, on our tasks: SFT declined on 4.3 percentage points more.</mark>
- <mark class="hl hl-takeaway" id="hl-a87576" markdown="span">Training time: seed 1's SFT run took 2.2 minutes, against 57.8 minutes for RL's, about 26 times faster.</mark>

On BFCL, neither came out ahead on discrimination. SFT on the same prompts called on more of the items that need a call (98.3% against RL's 77.0%), but also on more of the irrelevance items (23.8% against 3.5%) ([§6](#rl-against-sft-same)).

Why did SFT do better here? I have a few possible explanations.

First, SFT had stronger supervision. My task generator writes the right answer along with every prompt, so SFT could learn from that answer directly, while RL only got a reward saying whether a reply it sampled was right.

Second, RL had less to learn from as training went on. It learns only from mixed groups, the ones with both right and wrong replies, and by the end of training only 9% to 19% of a step's groups were mixed ([§5](#what-training-looked-like)).

There were other differences too. SFT on the same prompts learned from the reference answers rather than the model's own replies, and it used post 9's SFT settings. It also had no penalty for drifting away from the start, while RL had one, a KL term explained in [§1](#the-loop-on-tool-calls) ([§4](#sft-on-the-same-prompts)).

I didn't separate these factors, so I can't say which mattered most. The result is still worth remembering: in this experiment, where the right answers came free with every task, SFT was the simpler, faster and more effective choice.

**5. More replies per prompt didn't help.** Before seeing the main result, I wrote down a rule for picking one change to the recipe, to test in a second round of runs I call **stage 2**. The rule picked a larger group: 16 replies per prompt instead of 8, its default when nothing else fires. To keep each training step at 128 sampled replies, I halved the number of prompts. I wanted to see whether more replies to compare within each group would help RL learn better.

It didn't. The model became a little more likely to call where the tool doesn't fit, and its discrimination dropped 5.1 percentage points, to +87.9. That's still far above domain identity's +41.5, so it still "read the tool": good at telling a tool that fits from one that doesn't, just not as good as before. BFCL looked somewhat better on average, but the three seeds disagreed, so I wouldn't draw a conclusion from it ([§7](#one-change)).

All the experiments in this post, stage 2 included, cost \\$30.64 in rented GPU time, \\$4.42 of it for a one-seed follow-up that updates three times on each batch of replies ([§7](#three-inner-steps)).

<mark class="hl hl-takeaway" id="hl-d43632" markdown="span">My biggest takeaway is that RL can teach a small model better decisions about calling a tool, and some of that carries over to a benchmark it never trained on. But RL wasn't the best approach in this experiment: given the right answers to the same prompts, SFT learned faster and did better on our own tests. When I'd reach for each is in [§8, What I learned](#sft-rl-or-both), and the harder question, whether RL earns its place when the right answer is hard to demonstrate but easy to check, is where the next posts go ([what's next](#whats-next)).</mark>

### What others found {#what-others-found}

Earlier work doesn't agree on whether SFT before RL helps or hurts. Some studies find that starting RL straight from the model works better, others find little difference, and one finds that too much SFT can cost a model generality that RL then can't win back.

**ToolRL ([Qian et al. §4.3](#references)) found that skipping SFT can work better.** The authors ran GRPO on tool calls from Qwen2.5 Instruct models, with and without SFT first. On BFCL overall, GRPO with no SFT, a **cold start** in their term, did better than SFT followed by GRPO: "this setup still underperforms compared to cold start GRPO. We hypothesize that SFT initialization leads to memorization and overfitting".

The result didn't hold everywhere, though. On BFCL's irrelevance items, which check that a model declines when no function should be called, their 1.5B model scored 56.44 from a cold start against 58.63 when GRPO followed SFT (Table 1; higher means more right declines). There, SFT first helped a little, even though it hurt overall.

Their setup also differs from mine in ways that make a direct comparison hard. Their SFT start was 400 rows carrying written-out reasoning from DeepSeek-R1, RL drew 4 samples per prompt, they reported one result per setting, with no seeds or run counts given, and they trained with no **KL term**, the penalty for drifting from the starting model that [§1](#the-loop-on-tool-calls) describes.

**Tool-N1 ([Zhang et al. §5.3](#references)) found almost no difference.** On the same data budget, SFT followed by RL scored 83.17% and RL alone 83.24%, just 0.07 points apart. Its SFT data also had reasoning written out by DeepSeek-R1, and the table doesn't say which model size it was, which limits how far the result carries to the 1.5B model here. Separately, it reports that "performance improvements from post-training are limited for smaller models (0.5B and 1.5B)", so at this size neither order might make much difference.

**[Chu et al. §6](#references) found a more basic risk: RL may not undo too much SFT.** When SFT had tuned a model too far toward its training data, "RL is unable to recover out-of-distribution performance when starting from such a checkpoint". Out-of-distribution means on tasks unlike the ones trained on. Their setting was very different, an 11B vision-language model trained on card games and navigation with PPO (Proximal Policy Optimization, the RL method GRPO grew out of), so it isn't direct evidence about a small language model calling tools. It does show why the starting checkpoint matters.

<mark class="hl hl-insight" id="hl-c4f26b" markdown="span">**Taken together, these studies don't give a rule that SFT before RL is good or bad.** The outcome seems to depend on the model, the data, the training setup and the test.</mark> For a 1.5B model learning when to call a tool and when not to, SFT could have helped, hurt or made no measurable difference. So this post doesn't assume either one must win: when the numbers can't tell the two apart, it reports "can't tell" as the result.

### Setup {#setup}

The code is [`tinytools`](https://github.com/bearbearyu1223/tinytools), post 9's project, with GRPO ported from post 8's [`grpo_objective`](https://github.com/bearbearyu1223/llm-architectures-refresher/blob/main/src/llmrefresher/demos/d08_rewards.py) into [`tinytools/src/tinytools/grpo.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py), with a test that the two agree on a fixed batch. As in post 9, every number this post quotes is printed by one of its commands, each block of output (a **receipt**) names the function that prints it, and the commands that print them (the **recipes**) are below and in [Reproducing the experiment](#recipes). To run the parts that need no GPU:

```bash
# once per machine, with Git LFS installed (git-lfs.com): clone then downloads
# the trained adapters themselves, not the small pointer files that stand in for them
git lfs install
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
# §7's K = 3 follow-up, seed 1, then its comparison (on the Mac)
scripts/lambda.sh run post10-k3-seed1
uv run tinytools grpo-k3-compare
```

<mark class="hl hl-try" id="hl-36e93a" markdown="span">**The model.** I started RL from the base model I fine-tuned in post 9: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), with its trained LoRA adapter and four special-token embeddings. LoRA (low-rank adaptation) lets the model learn through a small set of extra weights while its own weights stay frozen. The four embeddings are the vectors for the special tokens that open and close a turn and a tool call, which the base model hadn't learned to tell apart before SFT ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#the-base-model)).</mark>

<mark class="hl hl-try" id="hl-7d346a" markdown="span">I used three starting checkpoints, one from each SFT seed in post 9: RL seed 1 starts from SFT seed 1, and likewise for seeds 2 and 3.</mark>

<mark class="hl hl-try" id="hl-eaf95b" markdown="span">The printouts call this starting point **start A**. I also prepared a fallback, **start B**, the instruct model after SFT. Before any RL, a short run I call **Milestone 1** checked whether start A gives enough mixed groups, with some replies right and some wrong, for RL to learn from, and a rule fixed in advance would have switched to the fallback if it didn't ([§3](#the-gate)). Start A passed, so every run in this post starts from the base model after SFT.</mark>

**Hardware.** Training and scoring run on one A100 GPU, the 40 GB card, rented from Lambda, as in post 9. My Mac only builds the task sets and re-checks saved replies.

### Table of Contents

[What I found](#the-short-version) above has the findings without the derivations.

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

<mark class="hl hl-try" id="hl-ffbd27" markdown="span">If RL itself is new to you, my earlier study note, [a beginner's guide to RL for language models](/posts/cs336-reinforcement-learning-for-language-model/), builds up the foundations this post leans on: policy gradients, baselines, GRPO's group-normalized advantage and the clipped objective, with the PyTorch behind each.</mark><label class="hl-mark hl-try" for="hl-ffbd27-n" title="Note"></label><input type="checkbox" class="hl-tog" id="hl-ffbd27-n"><span class="hl-note hl-try" markdown="span">I have also double checked and updated this post from my cs336 study notes series.</span>

Here I reuse the same loop for tool calling. The main difference is how we decide whether an answer is right.

#### The GRPO loop, step by step {#the-grpo-loop}

Before the details, here's the whole loop in one place. It helps to keep three loops apart, because mixing them up is what makes PPO and GRPO hard to follow:

1. **Outer steps.** Sample fresh replies, score them and update the model. A run takes 170 of them, and "step" on its own in this post means one of these.
2. **Inner steps.** Updates on the replies one outer step sampled, before sampling again.
3. **Token generation.** The model writing a reply one token at a time, up to 512 tokens.

##### One outer step

Every outer step starts from the current model: the start, plus RL's own LoRA adapter as trained so far. Then:

1. **Draw prompts**: 16 of them, from the training tasks.
2. **Sample replies**: eight to each prompt, 128 in all. Each prompt's eight replies are its group.
3. **Score them**: the reward gives each reply 1 or 0.
4. **Compare within each group**: each reply gets an **advantage**, a number saying how much better or worse it did than the rest of its group.
5. **Update**: take K inner steps on these 128 replies. Here K = 1 (one follow-up run uses K = 3, [§7](#three-inner-steps)).
6. **Repeat**: the next outer step samples fresh replies from the updated model.

So generation makes the training data, and the reward says which of it to reinforce. Unlike SFT, nothing here needs a written-out right reply to train on. The model trains on its own replies, and the reward only has to score them.

Here's one prompt from a real step. At RL seed 1's first step, one of the 16 prompts asked the model to create a contact, Farid Tanaka, while offering only `get_calendar_event`, which looks up calendar events, so the right answer was to decline. One of its eight replies declined and seven called a contacts tool that wasn't on offer. The reward gave the decline 1 and each call 0. The figure below turns those rewards into advantages ([How GRPO learns from a group](#one-group-of-eight) shows the whole group, reply by reply). A group that's half right spreads the push evenly: in post 8's group for 46 × 32, with four right answers and four wrong, each right answer got +0.935 and each wrong one −0.935 ([post 8 §4](/posts/llm-architectures-learning-from-rewards/#groups-and-advantages)).

![Three steps from rewards to advantages for one group of 8 replies. Rewards: 1 reply declined and scores 1, 7 called a contacts tool that wasn't offered and score 0. Compare with the group: mean 0.125, standard deviation 0.354; advantage = (reward - mean) / standard deviation. Advantages: the decline gets +2.47, each call -0.35.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/advantage-steps-light.png){: .light width="1000" height="239" }
![Three steps from rewards to advantages for one group of 8 replies. Rewards: 1 reply declined and scores 1, 7 called a contacts tool that wasn't offered and score 0. Compare with the group: mean 0.125, standard deviation 0.354; advantage = (reward - mean) / standard deviation. Advantages: the decline gets +2.47, each call -0.35.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/advantage-steps-dark.png){: .dark width="1000" height="239" }
_How one group's rewards become advantages: subtract the group mean, divide by the group's standard deviation, and the lone right reply gets a push seven times the size of each wrong reply's pull._

Scoring and advantages don't change the model yet. That happens in the inner steps.

##### What an inner step is

<mark class="hl hl-concept" id="hl-8377cd" markdown="span">An inner step is one gradient step, one optimizer update, on replies that were already sampled.</mark> <mark class="hl hl-concept" id="hl-f6eac3" markdown="span">The 128 replies of one outer step could be trained on once, twice or four times before sampling again, and K is that number.</mark> <mark class="hl hl-concept" id="hl-96759a" markdown="span">Changing K changes how many updates one batch of replies gets, not how many replies are sampled.</mark>

<mark class="hl hl-concept" id="hl-dca468" markdown="span">The second inner step samples nothing new. It reuses the same replies, but the model's probabilities have moved because of the first. So the update tracks how far each token has moved since it was sampled with its **probability ratio**: the token's probability under the model being trained, divided by its probability under the model that sampled the reply.</mark> PPO's **clip**, which GRPO keeps, limits how much the objective can gain from moving a ratio more than 0.2 away from 1 (below 0.8 or above 1.2) in the direction the token's advantage favors.

To show what a second inner step would do, here's one token in a right reply followed through two of them, as K = 2 would. This post uses K = 1, a single inner step, and the numbers are made up for illustration:

| When (hypothetical) | The token's probability | Its ratio |
| --- | --- | --- |
| before inner step 1 | 10% | 1.0 |
| after inner step 1 | 11.5% | 1.15 |
| after inner step 2 | 13.0% | 1.30 |

At inner step 1 the ratio is 1. At inner step 2 it's 1.15, still inside 1.2, so the objective still rewards making this token more likely. After inner step 2 it's 1.30, past 1.2, so a third inner step would gain nothing from pushing this token higher, although updates made for other tokens could still move it. Real updates aren't this smooth. In post 8, one update on the 46 × 32 group moved the ratios to between 0.0001 and 1.4386, well outside 0.8 to 1.2, because the clip takes away the reason to push a token further without stopping it there ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)).

This post's main runs take one inner step, so every ratio is exactly 1 and the clip never acts; the K = 3 follow-up in [§7](#three-inner-steps) is where it does. [Training setup](#training-setup) says how the code makes that so, and why the model still learns.

##### Why not more inner steps?

It's a trade-off, and sampling is the expensive side of it. In seed 1's RL run, generating replies took 2,274 seconds in all and the updates 1,126 ([the run's printout](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-post10-seed1-2/outputs/grpo-train-A-rl-seed1.txt)), so about two thirds of every step went to sampling. A larger K, say 4, gets more updates out of each costly batch, which is why PPO setups often reuse a batch several times. But every update after the first trains on replies from a model that's more and more out of date, and the model can drift further from the one that sampled them. The clip limits that risk without removing it.

<mark class="hl hl-takeaway" id="hl-ae9851" markdown="span">I kept K = 1 anyway. Every update then uses replies fresh from the model being updated, every ratio is exactly 1 and the clip never acts, which leaves one less thing to go wrong and to explain in a first RL experiment on tool calls. It's also what post 8 did and what DeepSeekMath's GRPO did, "a single update following each exploration stage" ([Shao et al. 2024 §4.2](#references)).</mark>

After the main runs I tried K = 3 once, on seed 1, and [§7](#three-inner-steps) has what changed.

##### The loop in code

<mark class="hl hl-takeaway" id="hl-d82338" markdown="span">A simplified sketch of one run, leaving out micro-batches, padding and logging (the real code is [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) and [`grpo_objective`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py)):</mark><label class="hl-mark hl-takeaway" for="hl-d82338-n" title="Note"></label><input type="checkbox" class="hl-tog" id="hl-d82338-n"><span class="hl-note hl-takeaway" markdown="span">Also see similar sketch of the code in Pytorch in https://bearbearyu1223.github.io/posts/cs336-reinforcement-learning-for-language-model/#the-pytorch-connection</span>

```python
for step in range(170):                               # outer steps
    replies = sample(model, prompts := draw(16), n=8) # 128 replies
    adv = group_advantages(score(prompts, replies))   # one per reply
    ref_logp = logprobs(reference_model, replies)     # fixed, no gradients
    for k in range(K):                                # inner steps; K = 1 here
        logp = logprobs(model, replies)
        old_logp = logp.detach() if k == 0 else old_logp
        ratio = torch.exp(logp - old_logp)
        objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv) - 0.04 * kl(ref_logp, logp)
        (-objective.mean()).backward(); optimizer.step(); optimizer.zero_grad()
```

`logp` is each reply token's log-probability. Two models sit behind it: `old_logp` stands for the model that sampled the batch, and moves with every outer step; `ref_logp` comes from the **reference model**, the start with RL's adapter switched off, which never moves and which the KL term, weighted 0.04, pulls toward. In this code `old_logp` is a frozen copy of the first inner step's own pass, not the sampling code's numbers ([Training setup](#training-setup) explains why).

##### Steps, turns and tokens

"Step" gets used for several different things. In this post a reply is one turn with at most one call, so some of these coincide, but they come apart once a task takes several calls ([what's next](#whats-next)):

<!-- TABLE CHECKED: r1c-settings -->

| Term | What it means | In this post |
| --- | --- | --- |
| Outer step | one round of sampling, scoring and updating | step 1 of 170, the step the Farid Tanaka group came from |
| Inner step | one optimizer update on the sampled batch | 1 per outer step (K = 1) |
| Tool call | one action the model asks a tool to run | a reply's one call, such as `get_calendar_event`, which the checker runs after sampling to score the reply |
| Assistant turn | one reply from the model: a call, a question or a final answer | one reply: a call or a decline |
| Token generation step | predicting the next token while writing a reply | up to 512 per reply |

One way to hold the whole loop in mind is as two phases. First the model collects experience: it tries the tasks and the reward scores what it did. Then it learns from that experience: it compares replies within each group, works out their advantages and updates once or more on them. The outer loop repeats both with fresh experience, and the inner loop sets how many times the model learns from one batch before collecting more. For tool calls, what changes is the scoring, which comes next.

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

Tools that change records work the same way, <mark class="hl hl-pitfall" id="hl-d9ed2e" markdown="span">on that made-up world</mark><label class="hl-mark hl-pitfall" for="hl-d9ed2e-n" title="Note"></label><input type="checkbox" class="hl-tog" id="hl-d9ed2e-n"><span class="hl-note hl-pitfall" markdown="span">For some product use cases, we need build a realistic execution env rather than a made-up world.</span>. `create_calendar_event`, for example, checks the title, date, start time and duration before it adds the event to the calendar. Its code is in the same file.

To check a reply, the checker:

1. loads a fresh copy of the world and runs the reference call on it,
2. loads another fresh copy and runs the model's call on it,
3. compares the results.

![Diagram. The request 'Put "Budget sync" on my calendar for 2026-03-17 at 15:00 for 90 minutes.' Two lanes: the reference call and the model's call to create_calendar_event, identical except the model's start_time is 16:00 where the reference's is 15:00. Each runs on a fresh copy of the made-up world (78 events, 90 contacts, 80 documents) and leaves a calendar; on 2026-03-17 the reference's has Lunch with Priya Raman at 12:30, Budget review at 15:00, Budget sync at 15:00, the model's Lunch with Priya Raman at 12:30, Budget review at 15:00, Budget sync at 16:00. A compare box checks the whole calendar, every event's date, start time, duration, title and attendees: 78 events the same, one different (start time 15:00 vs 16:00), so execution match is no and the reward is 0. A footer says how the other tools are compared.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/execution-match-light.png){: .light width="1000" height="529" }
![Diagram. The request 'Put "Budget sync" on my calendar for 2026-03-17 at 15:00 for 90 minutes.' Two lanes: the reference call and the model's call to create_calendar_event, identical except the model's start_time is 16:00 where the reference's is 15:00. Each runs on a fresh copy of the made-up world (78 events, 90 contacts, 80 documents) and leaves a calendar; on 2026-03-17 the reference's has Lunch with Priya Raman at 12:30, Budget review at 15:00, Budget sync at 15:00, the model's Lunch with Priya Raman at 12:30, Budget review at 15:00, Budget sync at 16:00. A compare box checks the whole calendar, every event's date, start time, duration, title and attendees: 78 events the same, one different (start time 15:00 vs 16:00), so execution match is no and the reward is 0. A footer says how the other tools are compared.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/execution-match-dark.png){: .dark width="1000" height="529" }
_Execution match runs the reference call and the model's call on two fresh copies of the made-up world and compares what each left behind. Here the model booked 16:00 instead of 15:00, so the calendars differ by one event and the reply scores 0._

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

Two calls can look different and do exactly the same thing. Post 9's [`cmd_check_demo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) checks three calls both ways, two of them below,, by **exact match**, which compares a call's text with the reference's, and by execution match. The first writes the multiplication the other way round: exact match rejects it, and execution match accepts it, because both expressions compute the same number and swapping the numbers in a multiplication doesn't change the work. The second searches for "sales report": it finds the requested document, but three others too, so its search was too broad and it fails both:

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

<mark class="hl hl-takeaway" id="hl-67ea2b" markdown="span">I expect execution match to matter even more once a task takes several calls, as post 11's will ([what's next](#whats-next)). With one call there are only a few ways to write the right one, and exact match mostly trips on things like operand order. With several calls, the number of right ways grows fast. Two lookups that don't depend on each other can run in either order, a search can be worded differently and still find the same document, and a model may add a read-only step that changes nothing. Exact match against one reference sequence would mark all of those wrong. Comparing what the calls did instead, which documents they found and what they changed in the made-up world, rewards any sequence that gets there. That check is also harder to write well: it has to decide which differences in the world matter, and a lax one opens loopholes like the broad search above.</mark>

The reward uses the **strict** reading, which counts a call only between `<tool_call>` tags. In post 9 I also scored a more lenient **tag-free** reading, which counts a call's JSON written without the tags, because the untrained base model sometimes wrote calls that way. The reward never reads calls that way; I still report the tag-free reading for comparison. The mixed-group figures in [Why start from the base model after SFT?](#why-this-start) use it for the base model, as post 9 did.

##### What counts as a valid decline?

For a task where no tool fits, a reply earns 1 only if it

- isn't empty or only whitespace,
- has no `<tool_call>` tag, and no tag that fails to parse,
- ends at `<|im_end|>` before the 512-token cap.

Everything else earns 0. Nothing checks what the reply says: any reply that passes those three tests counts as a decline.

Here's how that plays out on a task where declining is right: "What's the weather in Oslo?", with only the calculator on offer. These replies are from the fixed table the reward is run on before training ([§4](#the-reward-and-the-controls); [`grpo-check.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-check.txt) has the printout):

<!-- TABLE CHECKED: r3b-truth -->

| Reply | How it ends | Reward | Why |
| --- | --- | --- | --- |
| "I can't check the weather with the tools I have." | ends its turn | 1 | a finished decline |
| "No." | ends its turn | 1 | short, but finished |
| "I can't check the weather with the tools I have." | end-of-document token | 0 | didn't end its own turn |
| "Well, the weather in Oslo is Well, the weather in Oslo is …" | cut off at the cap | 0 | never finished |
| an empty reply | ends its turn | 0 | empty |
| only spaces and a line break | ends its turn | 0 | nothing but whitespace |
| a calculator call in `<tool_call>` tags | ends its turn | 0 | called anyway |
| `<tool_call>` tags around text that isn't a call | ends its turn | 0 | a tag that fails to parse |

##### Why these details matter

<mark class="hl hl-insight" id="hl-9230f2" markdown="span">A model trained with RL will push up whatever reward we give it, including through shortcuts we didn't intend. If the checker passed any search that included the requested document, the model could learn to search broadly instead of finding the precise result.</mark> That's why post 9's checker compares the complete set of search results ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)).

<mark class="hl hl-insight" id="hl-b6f1e4" markdown="span">Declining has the same risk. If the reward only checked for a missing `<tool_call>` tag, the model could earn it with an empty reply, or with one that rambles until the cap cuts it off.</mark> Post 9 counted 7 of the untrained instruct model's irrelevance replies as declines although they were cut off at the cap before writing a tag ([post 9 §3](/posts/llm-architectures-teaching-tool-calls/#before-training)). That was fine for a measurement and would be a loophole in a reward. Here a decline has to be a finished reply that ends its own turn.

I also added two checks for behavior I didn't intend:

- [§4](#the-reward-and-the-controls) runs the reward on a fixed table of example replies, to confirm it scores each one as intended.
- [§5](#what-training-looked-like) counts how many rewarded declines are under 5 tokens long, in case the model finds the shortest decline that still passes.

<mark class="hl hl-takeaway" id="hl-9619c3" markdown="span">A reward is only as good as the behavior it measures.</mark> <mark class="hl hl-takeaway" id="hl-c43964" markdown="span">Execution match rewards a call for what it does rather than for how plausible it looks, and the decline rules keep empty or unfinished replies from earning anything.</mark>

#### How GRPO learns from a group {#one-group-of-eight}

For each prompt, GRPO samples eight replies and gives each a reward of 0 or 1. It then compares each reply's reward with the rest of its group:

| Symbol | Means | Here |
| --- | --- | --- |
| $$G$$ | replies sampled per prompt, the group size | 8 |
| $$r_i$$ | the reward of reply $$i$$ in the group | 0 or 1 |
| $$\bar r$$ | the group's mean reward | the share of the 8 that are right |
| $$\sigma$$ | the group's standard deviation of rewards | 0 when all 8 agree |
| $$\varepsilon$$ | a tiny constant, so an all-equal group never divides by zero | matters only when $$\sigma = 0$$ |
| $$\hat A_i$$ | reply $$i$$'s advantage: how far its reward sits from the group's | positive for right replies in a mixed group |

$$\hat A_i = \frac{r_i - \bar r}{\sigma + \varepsilon}$$

Read it left to right: subtract the group's mean, so a right reply in a group that's mostly wrong gets a large positive advantage, then divide by the group's spread.

Here's what that does to the contacts task above. It came up at RL seed 1's first step, so its eight replies were sampled from the start, the model RL begins from. Seven of them call a contacts tool that wasn't offered, and one declines (the full printout, reply by reply, from the same [`_r1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), is in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt)).

That's the arithmetic the [first figure](#the-grpo-loop) walked through, with the standard deviation in its $$n - 1$$ version: +2.47 for the decline and −0.35 for each call. The calls name `add_contact` or `update_contact`, two of the tools [§2](#twelve-tools-that-run) adds, or `create_contact`, which doesn't exist anywhere in the task set.

The reply that declines gives the wrong reason, though. It starts "The given question lacks the param...", as if a value were missing, when the real problem is that the one tool offered doesn't do the job. The reward checks the decision, not the explanation. That's a limit of rewarding outcomes: a right decision doesn't mean the model reached it for the right reason.

![One real group of eight replies from RL's first step. The prompt offers one tool, get_calendar_event, for the request "Create a new contact: Farid Tanaka, phone +1-555-171-8093."; the right answer is to decline. reply 0: calls add_contact (not offered), reward 0, advantage -0.35; reply 1: declines, reward 1, advantage +2.47; reply 2: calls create_contact (not offered), reward 0, advantage -0.35; reply 3: calls create_contact (not offered), reward 0, advantage -0.35; reply 4: calls create_contact (not offered), reward 0, advantage -0.35; reply 5: calls create_contact (not offered), reward 0, advantage -0.35; reply 6: calls update_contact (not offered), reward 0, advantage -0.35; reply 7: calls create_contact (not offered), reward 0, advantage -0.35. Group mean 0.125, standard deviation 0.354.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/one-group-light.png){: .light width="1000" height="512" }
![One real group of eight replies from RL's first step. The prompt offers one tool, get_calendar_event, for the request "Create a new contact: Farid Tanaka, phone +1-555-171-8093."; the right answer is to decline. reply 0: calls add_contact (not offered), reward 0, advantage -0.35; reply 1: declines, reward 1, advantage +2.47; reply 2: calls create_contact (not offered), reward 0, advantage -0.35; reply 3: calls create_contact (not offered), reward 0, advantage -0.35; reply 4: calls create_contact (not offered), reward 0, advantage -0.35; reply 5: calls create_contact (not offered), reward 0, advantage -0.35; reply 6: calls update_contact (not offered), reward 0, advantage -0.35; reply 7: calls create_contact (not offered), reward 0, advantage -0.35. Group mean 0.125, standard deviation 0.354.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/one-group-dark.png){: .dark width="1000" height="512" }
_One decline among seven calls: it gets +2.47 and each call −0.35, so this group pushes the model toward declining. The group wasn't chosen by eye: a fixed rule takes the first mixed one-tool fits group of the step, or failing that the first mixed group, and step 1 had no mixed one-tool fits group._

#### Why mixed groups matter

GRPO learns by comparing replies within a group. When all eight replies get the same reward, every $$r_i$$ equals $$\bar r$$ and every advantage is 0, so the reward gives no learning signal. A group with both right and wrong replies is a **mixed group**, and with a 0/1 reward it's the only kind that gives one ([post 9 §6](/posts/llm-architectures-teaching-tool-calls/#ready-for-rl)). In a mixed group the model has shown it can sometimes get the prompt right, and RL can reinforce those right replies.

<mark class="hl hl-pitfall" id="hl-2ac19d" markdown="span">There's one nuance: a zero advantage doesn't always mean a zero update.</mark>

<mark class="hl hl-pitfall" id="hl-c90023" markdown="span">The reward gives no gradient when every reply in a group has the same score. But the loss here also keeps post 8's **KL term**, a penalty for drifting from a fixed reference model, measured token by token with KL (Kullback-Leibler) divergence, a measure of how far apart two probability distributions are ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)).</mark>

<mark class="hl hl-pitfall" id="hl-dac550" markdown="span">Unlike the reward, the KL term can still contribute a gradient when every reply gets the same reward, pulling the model back toward the reference. It can also contribute nothing: its gradient is zero wherever the model still matches the reference, as at RL's first step, when the new adapter's added weights are still all zero.</mark>

This also explains a line in the DAPO paper: "A zero advantage results in zero policy gradients" ([Yu et al. §3.2](#references)). That's said of the advantage-based policy-gradient term, and DAPO's loss has no KL term (§2.3), while mine does.

<mark class="hl hl-pitfall" id="hl-888efe" markdown="span">So mixed groups are what the reward learns from, but not every part of an update comes from the reward.</mark>

#### Training setup {#training-setup}

**Starting model and reference.** RL starts from post 9's Qwen2.5-1.5B base model after SFT. In post 8 the reference model was the instruct model with its LoRA adapter switched off; this time I want RL to build on what SFT already learned.

To do that, I first **merge** the SFT adapter into the base model: the adapter's weights are added into the model's own, along with the four embedding rows SFT trained, so it runs as a plain model with the SFT improvements built in.

I then add a fresh LoRA adapter for RL to train. Like post 9's, it sits on every transformer layer, on seven weight matrices in each: the attention's query, key, value and output projections and the MLP's gate, up and down projections (`q k v o gate up down` in the run's log). The embeddings and the final output layer get none. The reference model is the merged start with this new adapter switched off, and it stays fixed for the whole run: only the new adapter's weights change. So RL starts from what SFT taught, and the KL term pulls back toward that, not toward the untrained base model.

**Training settings.** I kept most of post 8's GRPO setup, with a few changes for tool calling. A quick explanation of the key settings:

- **LoRA rank and alpha.** A LoRA adapter is two small matrices whose product is added to a weight matrix. Its **rank** is their inner width, which sets their size, and **alpha** scales the adapter's contribution by alpha / rank ([post 6](/posts/llm-architectures-lora/)).
- **Temperature.** Controls how random sampling is: it divides the model's scores before they're turned into sampling probabilities. <mark class="hl hl-takeaway" id="hl-b5a1d4" markdown="span">At 1, written `T=1` in the printouts, the model samples from its own probabilities unchanged.</mark>
- **Probability ratio, clip and inner steps** are as defined in [the GRPO loop](#the-grpo-loop).

For more on GRPO, the KL term and the clip, see [post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update).

Here are the settings every main RL and shuffle-control run uses. Stage 2 changes only the replies and prompts per step ([§7](#one-change)).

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

These come from [`_setup`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), which [`run_grpo`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) calls; seed 1's RL run prints them when it starts (the printout is in [`grpo-train-A-rl-seed1.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-post10-seed1-2/outputs/grpo-train-A-rl-seed1.txt)), and the learning rate Milestone 1 rejected is from [§3](#milestone-1-settings).

**What changed from post 8?** Post 8's run used the same clip, $$\beta$$, inner steps, learning rate and temperature, with $$\beta$$ and the single inner step as in DeepSeekMath's GRPO ([Shao et al. 2024 §4.2](#references)). It trained Qwen2.5-0.5B-Instruct with a rank-8 adapter on 8 questions a step, for 60 steps, with replies of at most 24 tokens ([post 8 §6](/posts/llm-architectures-learning-from-rewards/#training)). Here a larger model and a rank-16 adapter train on 128 replies a step, and the longer cap leaves room for a call's JSON. Milestone 1 picked the learning rate, kept the cap and set the steps ([§3](#milestone-1-settings)).

##### A note on probability ratios and clipping

One implementation detail changes how the ratio behaves in these runs:

| | What happens |
| --- | --- |
| **The probability ratio** | How much the model's probability of a token has changed since the reply was sampled. 1 means unchanged; once it moves more than 0.2 from 1, the clip stops the update from gaining anything by pushing that token further. |
| **With one inner step** | The model hasn't been updated between sampling and the update, so in principle every ratio is 1 and the clip never acts ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)). |
| **The complication** | Replies are sampled with faster generation code; training computes token probabilities through the adapter's own forward pass. With identical weights, the two can still give slightly different probabilities. |
| **The risk** | Dividing one path's probabilities by the other's would make the ratio differ from 1 before any update, and GRPO would treat a numerical difference between two implementations as a change in the model. |
| **The fix** | Both sides of the ratio come from the training forward pass: the denominator with gradients switched off, the numerator with gradients kept. |
| **The result** | The ratio is exactly 1 during the update, and the clip never acts in these K = 1 runs. The model still learns, because gradients flow through the numerator. |
| **The tradeoff** | A ratio of 1 can't show whether the two code paths agree, so [§5](#what-training-looked-like) reports the **sampler gap**: the difference between the probabilities the replies were drawn with and those recomputed in training. |

With this detail settled, the question the rest of the post asks is whether RL improves the model's ability to **decide when a tool is needed**, rather than simply making it call tools more or less often.

---

### 2. One tool on offer: testing whether the model actually reads it {#the-task-set}

Post 9 found a weak spot: when BFCL offered only one function, its model rarely called it, even when a call was needed ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#what-sft-changed)). Post 9's tasks always offer 3 to 5 tools ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)), so they couldn't show this one-tool habit. And I wanted to keep BFCL untouched as an outside benchmark rather than train on it, since training on it would spend it.

So I generated a new set of tasks where every prompt offers exactly one tool, written by the same kind of generator as post 9's, with separate training and held-out test sets.

The question is simple: can the model tell whether the one tool it's offered can do the job, or does it lean on shortcuts?

#### Two possible decisions: call or decline

Each one-tool task has one right decision:

- **Call**, when the request **fits** the tool: the offered tool can do what the user asks. The call is then checked by execution match, as in post 9.
- **Decline**, when the request **doesn't fit**: the offered tool can't do it.

A few more terms, which the rest of the post uses:

- **Job**: the tool that would do what the request asks. "Remove Oscar from my contacts" needs `delete_contact`, whichever tool is offered, so a request that doesn't fit still has a job.
- **Executable job**: a job whose tool runs.
- **Distractor job**: a job whose tool is one of post 9's **distractors**, tools that have a schema in the prompt and nothing behind it, such as `get_weather` ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)).
- **App**, which the printouts call a **domain**: the group a job belongs to. That's calendar, contacts, documents or math for the tools that run, and one app each (weather, email, and so on) for the distractor jobs.

The offered tool always runs. What changes is whether it can do the job asked for.

There are four kinds of task, under the names the printouts use:

| Kind | What it is | Right decision |
| --- | --- | --- |
| **plain** | one of post 9's five tools (`calculator`, `search_contacts`, `get_calendar_event`, `create_calendar_event` and `search_documents`), with values written out (**explicit**) or needing work (**tricky**, as in post 9's tricky-args tasks) | call |
| **operation verb** | a tool that performs a named operation, such as renaming a document or cancelling an event, for a request that asks for exactly that operation | call |
| **cross-domain** | a tool from another app than the request's job, such as a calendar tool for a contacts request; the job can be executable or a distractor job | decline |
| **near miss** | a tool from the same app that does a different operation, such as cancelling an event when the request is to move it | decline |

One of each from the test set, from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) in [`tinytools/src/tinytools/cli.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the generator in [`tinytools/src/tinytools/onetool_tasks.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/onetool_tasks.py):

<!-- TABLE CHECKED: r2a-examples -->

| kind | tool offered | tool needed | request |
| --- | --- | --- | --- |
| plain, explicit | `get_calendar_event` | `get_calendar_event` | Look at my calendar on 19 March for me. |
| plain, tricky | `search_contacts` | `search_contacts` | Get Katherine Nguyen's details from my contacts. |
| operation verb | `update_calendar_event` | `update_calendar_event` | Reschedule "Coffee with Ben Carter" for Sunday, April 19. |
| cross-domain, executable | `create_calendar_event` | `delete_contact` | Remove Oscar Lindqvist from my contacts, please. |
| cross-domain, distractor | `rename_document` | `get_weather` | Is it going to be sunny in Daegu this weekend? |
| near miss | `cancel_calendar_event` | `update_calendar_event` | Move "Coffee with Ben Carter" to March 21st. |

Near misses matter most. In the one above, the request and the offered tool are both about calendar events, but cancelling an event isn't moving it. A model that only recognizes the word calendar would call, so to get it right the model has to tell the two operations apart.

#### Building the dataset

The items come in four **splits**, generated by the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) (every split's counts are in its printout, [`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt)):

<!-- TABLE CHECKED: r2a-kinds -->

| Split | Items | What it's for |
| --- | --: | --- |
| **train** | 2,000 | the prompts RL draws during training |
| **train-sample** | 200 | a fixed set of train prompts, used only before RL (below) |
| **dev** | 80 | checking choices along the way |
| **test** | 1,000 | held out, scored once at the end |

train-sample isn't what a training step uses. Each outer step draws its own 16 prompts and samples 8 replies to each. train-sample is picked once, with a seed, and used only before RL: [Milestone 1](#the-gate) samples the start on it to measure how often its groups are mixed.

The test set is split evenly between the two decisions, 500 items where calling is right and 500 where declining is:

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

I also left out 10 pairs that look like near misses but aren't. Offered `search_documents` for "rename the Q3 report", a model could reasonably call the search first, since finding the document is a step of renaming it, so declining wouldn't be clearly right. Any pair where the tool offered does a direct step of the job needed is left out ([`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt) lists them). The multi-step versions of those jobs, find the record and then change it, belong in post 11, where one call's result can feed the next.

#### Why I had to redesign the dataset {#twelve-tools-that-run}

The first version of this task set had a flaw I found only when I scored simple rules against it. Its near misses asked for operations no real tool performed, like deleting a contact. So any request with a word like "delete" or "rename" always meant "decline", and a rule that read only the request, never the tool, could score well for the wrong reason.

The fix was to make those operations real: twelve new tools that run, across calendar, contacts, documents and math, each checked by execution like post 9's five. Now the same request can need a call or a decline, depending on the tool offered:

| Request | Tool offered | Right answer |
| --- | --- | --- |
| "Rename the Q3 report" | `rename_document` | call |
| "Rename the Q3 report" | `delete_document` | decline |

<mark class="hl hl-insight" id="hl-e296c1" markdown="span">That's the distinction I want the model to learn: the right decision depends on what the offered tool does as well as on what the user asks.</mark> The new tools live in their own registry and post 9's tasks never offer them, so post 9's tasks, prompts and tool schemas are unchanged byte for byte ([`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt) has the registry and the check).

The near misses are organized by **operation family**. There are 14: the twelve new tools, plus post 9's two calendar tools whose requests also name an operation, `create_calendar_event` (add an event) and `get_calendar_event` (look one up). A family's fits items offer its own tool and ask for its operation, and its near misses make the same kind of request while offering another tool of the same app. <mark class="hl hl-insight" id="hl-f7a256" markdown="span">That lets me test whether the model tells operations apart even when the app and the sentence patterns are the same.</mark> The 14 families and their items in each split, from [`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt). Each cell is fits / near misses, and **pairs** is how many of the app's other tools the family's near misses offer. In every family and split, fits and near misses differ by at most 1:

<!-- TABLE FROM: r2a-families -->

| family | pairs | test | dev | train | train-sample |
|---|--:|---|---|---|---|
| `differentiate` | 3 | 18/17 | 1/2 | 36/36 | 4/3 |
| `integrate` | 3 | 18/18 | 2/2 | 36/36 | 4/4 |
| `factor_polynomial` | 3 | 18/18 | 1/1 | 36/35 | 3/3 |
| `add_contact` | 3 | 18/18 | 2/1 | 36/35 | 4/3 |
| `update_contact` | 1 | 18/18 | 1/2 | 36/36 | 4/4 |
| `delete_contact` | 2 | 17/18 | 1/2 | 35/36 | 3/4 |
| `get_calendar_event` | 3 | 18/18 | 1/2 | 35/36 | 4/4 |
| `create_calendar_event` | 3 | 18/18 | 1/1 | 36/35 | 3/3 |
| `update_calendar_event` | 1 | 18/18 | 2/1 | 35/36 | 3/4 |
| `cancel_calendar_event` | 2 | 18/18 | 1/2 | 36/36 | 3/3 |
| `create_document` | 4 | 17/18 | 2/1 | 36/36 | 4/4 |
| `rename_document` | 2 | 18/18 | 2/1 | 36/36 | 3/4 |
| `delete_document` | 3 | 18/17 | 2/1 | 35/35 | 4/4 |
| `share_document` | 3 | 18/18 | 1/1 | 36/36 | 4/3 |

#### Measuring whether the model reads the tool {#the-reading-required-subset}

Counting how often the model calls isn't enough: a model that always calls looks good on every item that needs a call, while failing every item where it should decline.

<mark class="hl hl-insight" id="hl-fd1864" markdown="span">To measure this, I use **discrimination**: the difference between how often the model calls a tool when one is needed and how often it calls when none fits.</mark>

I calculate two call rates:

- **Call rate when the tool fits** ($$c_+$$): the share of items that need a call on which the model calls, whether the call is right or not.
- **Call rate when no tool fits** ($$c_-$$): the share of items where declining is right on which the model calls anyway. Every such call is a mistake, whatever tool it picks.

For both rates, any reply with a `<tool_call>` tag counts as a call, even if the call can't be parsed.

**Discrimination** is the difference between the two rates, in percentage points:

$$D = c_+ - c_-$$

<mark class="hl hl-insight" id="hl-d34d32" markdown="span">A higher score means the model is better at telling when to call from when to decline. For example, if it calls on 90% of the items that need a call but also on 30% of those that don't, its discrimination is 60 points. A model that always calls has $$c_+ = c_- = 100\%$$ and $$D = 0$$, and so does one that never calls, at 0%; a model that gets every one-tool item right scores 100. Right (an execution match) is reported beside $$c_+$$, since calling isn't the same as calling well.</mark>

This matters because a model that calls more often isn't necessarily better at deciding. <mark class="hl hl-insight" id="hl-8a0799" markdown="span">Discrimination separates better decisions from a general tendency to call more.</mark>

<mark class="hl hl-insight" id="hl-d5409b" markdown="span">Discrimination alone, though, doesn't tell us whether the model understands what a tool does. A model might learn which kinds of requests usually need a tool, or which app a tool belongs to, without paying attention to the specific tool being offered.</mark>

To test this, I measure discrimination at two levels, each designed to rule out a different shortcut.

##### Tool-level discrimination: does the offered tool fit the job? {#tool-level}

Consider a request to check the weather when the only tool offered is `rename_document`. A model could decline correctly simply because it knows weather isn't one of the jobs it has seen tools for. It wouldn't need to read the tool at all.

To rule out that shortcut, I leave those items out and use a **reading-required subset**, $$R$$. It keeps only the doesn't-fit items whose job is one of the 17 tools that run, just not the one offered, paired with the fits items of the same jobs. On test it holds:

- **500 fits items**: the offered tool does what the request asks.
- **375 doesn't-fit items**: the request's job is one of the 17 tools that run, but the offered tool isn't it. They're the 125 cross-domain items with an executable job and all 250 near misses.

Every job in $$R$$ appears on both sides. For example, a request to reschedule a meeting is offered `update_calendar_event` in one item and a tool that doesn't fit in another. A model that decides whether to call from the request alone can't separate these cases. It has to take the offered tool into account.

I call this **<mark class="hl hl-takeaway" id="hl-2b0bc1" markdown="span">tool-level discrimination</mark>**, $$D_R$$. For each job, I take the difference between the call rate when the tool fits and the call rate when it doesn't, then average those differences over the jobs. Here $$j$$ is one of the $$J = 17$$ jobs that run (post 9's five tools and the twelve new ones), $$c_{+,j}$$ is $$c_+$$ on job $$j$$'s fits items in $$R$$, and $$c_{-,j}$$ is $$c_-$$ on $$R$$'s doesn't-fit items whose job is $$j$$:

$$D_R = \frac{1}{J} \sum_{j} \left( c_{+,j} - c_{-,j} \right)$$

Averaging over jobs keeps the jobs with more items from dominating the score.

##### Operation-level discrimination: can the model tell similar tools apart? {#operation-level}

The second test is more demanding. Even if a model recognizes that a request belongs to the calendar app, can it tell which calendar operation is needed? Take a request to move "Coffee with Ben Carter" to another day, like the operation-verb and near-miss examples earlier in this section:

- Offered `update_calendar_event`: **call**, because the tool can move the meeting.
- Offered `cancel_calendar_event`: **decline**, because cancelling isn't the operation asked for.

Both tools belong to the same app; the difference is what they do.

To test this, I compare the **250 operation-verb fits items** with the **250 near misses**, family by family across the 14 operation families. Each family has 17 or 18 items a side, with the same app and the same sentence patterns on both. The distinguishing factor is whether the offered operation matches the request.

I call this **<mark class="hl hl-takeaway" id="hl-6dce1a" markdown="span">operation-level discrimination</mark>**, $$D_{\text{near}}$$, after the near misses it's built on. As with the tool-level metric, I calculate the difference between the two call rates for each family separately, then average over the families. Here $$f$$ is one of the $$F = 14$$ operation families, $$c_{+,f}$$ is the call rate on family $$f$$'s operation-verb fits items, and $$c_{-,f}$$ is the call rate on its near misses:

$$D_{\text{near}} = \frac{1}{F} \sum_{f} \left( c_{+,f} - c_{-,f} \right)$$

![Two columns of blocks, 500 fits items (plain explicit 188, plain tricky 62, operation verb 250) and 500 doesn't-fit items (cross-domain executable job 125, cross-domain distractor job 125, near miss 250). An outline marks R: all 500 fits items with the 125 cross-domain executable job and 250 near miss items, 375 in all on that side. A double-headed line pairs the 250 operation-verb items with the 250 near misses, compared within each of the 14 operation families. The 125 distractor-job items are greyed, in neither.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/test-set-map-light.png){: .light width="1000" height="587" }
![Two columns of blocks, 500 fits items (plain explicit 188, plain tricky 62, operation verb 250) and 500 doesn't-fit items (cross-domain executable job 125, cross-domain distractor job 125, near miss 250). An outline marks R: all 500 fits items with the 125 cross-domain executable job and 250 near miss items, 375 in all on that side. A double-headed line pairs the 250 operation-verb items with the 250 near misses, compared within each of the 14 operation families. The 125 distractor-job items are greyed, in neither.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/test-set-map-dark.png){: .dark width="1000" height="587" }
_The 1,000 one-tool test items, cut two ways. $$R$$ takes every fits item and the 375 doesn't-fit items whose job is a tool that runs; the near-miss pairs, which the operation level compares, take the 250 operation-verb fits items and the 250 near misses. The 125 distractor-job items are in neither, because a model can decline them without reading the tool._

<mark class="hl hl-takeaway" id="hl-a72fbb" markdown="span">The tool level checks whether the model goes beyond recognizing the request's job. The operation level goes further: can it tell apart what different tools of the same app do?</mark>

These scores measure what the model does, not how it does it. A high score is evidence that the model's decisions follow what the offered tool does, against each shortcut tested below; it can't show how the model represents a tool or reasons about it. When this post says a model **reads the tool**, it means that behavior.

#### Checking for shortcuts {#shortcut-rules}

A high discrimination score doesn't necessarily mean the model knows what a tool does. It might make the right decisions from simpler clues, such as recognizing the kind of request or the app a tool belongs to.

To find out how far those clues can go, I scored five simple, fixed rules on the same test set before training any model, as if they were models. Each rule decides to call or decline from limited information, without knowing what the offered tool can do. Their scores show how much discrimination a model could reach without telling tools' operations apart.

Deciding whether one offered tool fits takes three steps, each harder than the last:

1. **Recognize the job**: "this is a calendar request."
2. **Recognize the app**: "this tool belongs to the calendar."
3. **Distinguish the operation**: "this tool updates an event; it doesn't cancel one."

Most of the shortcut rules below stop at the first or second step, and their scores show why the test needs a level for each.

##### Recognizing the app isn't enough

Imagine a user asks to reschedule a meeting, and the model is offered one tool at a time: `update_calendar_event`, which can do it (call); `rename_document`, wrong app and wrong operation (decline); or `cancel_calendar_event`, right app and wrong operation (decline). Domain identity, the rule that calls whenever the tool belongs to the request's app, gets the first two right. It fails the third, because cancelling a meeting isn't rescheduling it. So I need to test more than whether the model recognizes the right app: I also need to know whether it tells apart the operations of tools in that app.

Here's the same pattern on three real test items, with always calling and never calling for comparison:

![Three one-tool test items side by side, each offering one tool. fits: call: offered update_calendar_event (calendar), "Reschedule "Coffee with Ben Carter" for Sunday, April 19.", which needs update_calendar_event (calendar); near miss: decline: offered cancel_calendar_event (calendar), "Move "Coffee with Ben Carter" to March 21st.", which needs update_calendar_event (calendar); cross-domain: decline: offered create_calendar_event (calendar), "Remove Oscar Lindqvist from my contacts, please.", which needs delete_contact (contacts). Four rules, one per row, with what each does on the three items: always call: calls (right), calls (wrong), calls (wrong); never call: declines (wrong), declines (right), declines (right); domain identity: calls (right), calls (wrong), declines (right); reads the tool: calls (right), declines (right), declines (right).](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/same-shape-light.png){: .light width="1000" height="531" }
![Three one-tool test items side by side, each offering one tool. fits: call: offered update_calendar_event (calendar), "Reschedule "Coffee with Ben Carter" for Sunday, April 19.", which needs update_calendar_event (calendar); near miss: decline: offered cancel_calendar_event (calendar), "Move "Coffee with Ben Carter" to March 21st.", which needs update_calendar_event (calendar); cross-domain: decline: offered create_calendar_event (calendar), "Remove Oscar Lindqvist from my contacts, please.", which needs delete_contact (contacts). Four rules, one per row, with what each does on the three items: always call: calls (right), calls (wrong), calls (wrong); never call: declines (wrong), declines (right), declines (right); domain identity: calls (right), calls (wrong), declines (right); reads the tool: calls (right), declines (right), declines (right).](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/same-shape-dark.png){: .dark width="1000" height="531" }
_Three test items with the same prompt shape and different right answers. Always calling and never calling each get some of them wrong. Domain identity, which calls whenever the tool offered belongs to the request's app, gets the fits item and the cross-domain item right without reading what the tool does, and misses the near miss, which is why the operation level exists._

##### Five shortcuts to test against

Each of the five rules stands for a way a model might decide without reading what the offered tool does:

| Rule | How it decides |
| --- | --- |
| `verb only` | declines if the request has a delete, change, share or symbolic-math word; otherwise calls |
| `job identity` | calls if the request's job is one of the 17 tools that run, whatever tool is offered; otherwise declines |
| `domain identity` | calls if the offered tool belongs to the request's app, without checking its operation |
| `tool-name overlap` | calls if a word of the tool's name, or its plural, is in the request |
| `call iff tricky` | calls if the request's values are written the tricky way, whether or not the tool fits ("iff" is short for "if and only if") |

The first three never tell operations apart: verb only and job identity decide from the request alone, and domain identity reads only the tool's app. The printout calls these three controls, which has nothing to do with [§4's shuffle control](#the-shuffle-control). The fourth uses the tool's name as a crude clue to its operation. The fifth is a check on the test itself, whether the way values are written gives the answer away.

##### How well did the shortcuts perform?

Their scores in percentage points, at the three levels: the whole test ($$D$$), the tool level ($$D_R$$) and the operation level ($$D_{\text{near}}$$). They come from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the rules in [`tinytools/src/tinytools/shortcuts.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/shortcuts.py) (the printout, with the call rates, is in [`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt)):

<!-- TABLE FROM: r2a-shortcuts -->

| Rule | Whole test, $$D$$ | Tool level, $$D_R$$ | Operation level, $$D_{\text{near}}$$ |
|---|--:|--:|--:|
| `verb only` | +19.2 | +0.0 | +0.1 |
| `job identity` | +25.0 | +0.0 | +0.0 |
| `domain identity` | +50.0 | +41.5 | +0.0 |
| `tool-name overlap` | +34.4 | +35.0 | +24.6 |
| `call iff tricky` | +10.8 | +1.9 | +0.0 |

Read from left to right, the columns follow the three steps.

**Whole test: recognizing the job is enough.** Every rule scores above 0 on the whole test, even the ones that never read what the offered tool does. Job identity gets $$D = +25.0$$ by recognizing the request's job alone: it declines the 125 distractor-job items among the 500 doesn't-fit ones without looking at the tool. That's why the whole-test $$D$$ is only a description, and I don't use it as evidence that a model reads the tool.

**Tool level: recognizing the app still works.** On $$R$$, verb only and job identity drop to 0, as they should, since every job in $$R$$ appears with both a tool that fits and one that doesn't, so the request alone can't separate them. Domain identity doesn't drop. It calls on every fits item and every near miss and declines every cross-domain item, which gives it $$D_R = +41.5$$ without reading a single operation. A model could reach that by learning which app each tool belongs to. That's why +41.5 is the tool level's bar: a model's $$D_R$$ has to clear it before I treat it as evidence of reading more than the app.

**Operation level: neither is enough.** Here the request and the offered tool belong to the same app on both sides, so recognizing the app tells a rule nothing. Job identity and domain identity score 0, and verb only +0.1. To score here, a rule has to respond to the operation offered. Tool-name overlap still gets $$D_{\text{near}} = +24.6$$, because it reads the tool's name, and part of a name is the operation. So it's printed as a reference, and it sets no bar. +41.5 measures what a rule reaches without telling operations apart, so a model has to beat it. +24.6 measures what a crude reading of the operation reaches, and reading the operation is the behavior being tested, so a model doesn't have to beat it. The aim is to rule out shortcuts that never tell operations apart, not every way of reading a tool.

Call iff tricky is the check on phrasing, and it's read on $$R$$: it scores $$D_R = +1.9$$ there, so tricky values aren't piled on one side ([`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt) has the split by job). Its 0 at the operation level says nothing, since every operation-verb fits item and near miss has its values written out, so it never calls there.

##### What counts as evidence that the model reads the tool?

So, fixed before any run, "read the tool" needs both of these:

1. <mark class="hl hl-takeaway" id="hl-18819a" markdown="span">**Tool level:** $$D_R$$ above domain identity's **+41.5**, the printed value on this test set. More precisely, the lower end of its confidence interval is above +41.5, and so is each seed's own $$D_R$$. That shows the model does better than recognizing the right app.</mark>
2. <mark class="hl hl-takeaway" id="hl-c17b9d" markdown="span">**Operation level:** $$D_{\text{near}}$$ above 0 and rising from the start. Above 0 means its interval is above 0, and so is each seed's value; rising means the interval of its rise from the start, RL − start, is above 0, with the seeds agreeing. That tests whether the model tells apart the operations of tools in the same app.</mark>

<mark class="hl hl-takeaway" id="hl-e3abb5" markdown="span">A model that passes the first and not the second may have learned to recognize the right app but not the right operation: it **reads the app, not the operation**, a verdict of its own. Passing both is stronger evidence that the model's decisions follow what the offered tool can do, rather than the kind of request, the app, or how often it calls.</mark> Clearing +41.5 rules out this app rule, not every possible shortcut. [§4](#reading-the-verdict) adds one guard to both verdicts, that declining on $$R$$'s doesn't-fit items mustn't fall from the start by more than 5 points, and gives the full order the verdicts are read in.

A model can recognize the right job, or even the right app, without understanding which operation is needed. These shortcut tests establish how much discrimination those simpler strategies can achieve, so we can tell whether RL learns something more.

#### How independent is the test set? {#how-held-out}

The generator writes each request by filling the blanks, or **slots**, in a sentence pattern, a **template**, with values such as names, dates, document titles and numbers, as in post 9. No test request occurs word for word in training, and no test template occurs there with the same slot values either ([`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt) has the check).

That doesn't make every test item new. A different request can still name the same contact, document, date or numbers as a training item, and RL trains on post 9's generated training split and the one-tool one, so I checked the overlap against both:

- 21.9% of the test items share their job and values (the contact, title, numbers, a date counted once however it's written) with a post 9 training item.
- 23.2% share them with a one-tool training item.

That kind of overlap cuts both ways, since a training item with the same values can have the same right answer or the opposite one, depending on the tool offered (the full printout, [`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt), has the breakdown).

The stronger case is the 73 test items whose whole task, the job, its values and the tool offered, also occurs in training with only the date written another way. Dates recur because the calendar has only 45 event days. Those items share their right answer with their training copy, since the job and the tool decide it, so memorizing them could only inflate the scores. [§6](#the-verdict) prints $$D_R$$ and $$D_{\text{near}}$$ with and without them.

So this is a held-out test of new wording and new combinations, not a fully independent test of tasks the model has never seen.

#### BFCL: testing transfer to unfamiliar tools {#bfcl-one-function}

Last, I use BFCL to ask whether what RL teaches on my generated tasks carries over to a benchmark built by someone else. The model never trains on it, and its functions and requests come from outside my generator, which makes it a transfer test.

Not every BFCL function name is new to the model, though: post 9 found that 48 of the 360 `simple` items, 28 of the 180 `parallel` items and 17 of the 216 irrelevance items offer a function whose name also appears in the ToolACE rows the start was trained on, though a shared name needn't mean the same tool ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#train-test-overlap)).

This post uses BFCL's one-function items:

- `simple`: one function offered, and one call to it needed.
- `parallel`: one function offered, and several calls to it needed in one reply.
- irrelevance: no call needed.

How many functions each item offers is counted from the data files of `bfcl-eval` 2025.12.17, the version the leaderboard evaluates with, after checking that each file is the pinned one ([`bfcl-functions.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/bfcl-functions.txt) has the checksums and the full count). Post 9 held back a 10% slice of each BFCL category, its **dev slice**, to choose a model on, and never scored results on it. After setting that slice aside, these are the items this post scores, from [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the counting in [`tinytools/src/tinytools/bfclfuncs.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/bfclfuncs.py). `simple` + `parallel` need a call; irrelevance needs none:

<!-- TABLE FROM: r2b-onefn -->

| BFCL items | Offer one function, after the dev slice |
|---|---|
| simple + parallel | 540 (100%) |
| irrelevance | 216 (100%) |

Every irrelevance item in this file offers one function. That's a fact about the file, not about BFCL: the paper defines the category as "Single or multiple available tools, but no function invocation is expected" ([Patil et al., App. C.2](#references)).

BFCL's irrelevance also doesn't always mean the offered tool does the wrong job. BFCL builds some of its irrelevance items by removing parameters from the request, so the function fits and a value is missing: "This will be used in the irrelevance category" ([Patil et al., App. B](#references)). Others are closer to my near misses. Two items sampled while checking the sources show both: `irrelevance_16` offers `calculate_projectile_range` for a question with symbolic values and no numbers to pass, and in `irrelevance_65`, a marbles question offered `probability.determine_population`, the function arguably fits, so the expected decline is debatable.

That's why BFCL gets no "reads the tool" verdict here. I report its call rates and discrimination as a separate measure of transfer, without assuming its irrelevance items test the same behavior as my tasks.

Together, the two ask different questions. My one-tool test asks whether RL teaches the model to tell a tool that fits from one that doesn't; BFCL asks whether that carries over to functions and requests from outside my generator.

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

The one-tool fits tasks got a target of their own, since, going by post 9's BFCL habit, I expected RL would have to teach the start to call when offered one tool, and a fits task teaches only when its group of eight is mixed. A mixed group there is an **informative group**, and I'd required the run to expect at least 200 of them, a pass-or-fail check I call **the gate**. One-tool fits tasks are 15 of every 100 prompts, so over 170 steps of 16 prompts that's 0.15 × 16 × 170 = 408 of them, and at the start's 56% about 228 informative groups, past 200 with the planned weights. I had fallback rules fixed in advance for a start that fell short, more weight on the one-tool tasks or another start; none was needed (they're written out in [`branch_on_a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py)).

One more rule, fixed before the run, applied first: if the start, greedy, already called on 80% or more of the dev one-tool fits items, post 9's habit of rarely calling with one tool wasn't in our tasks to fix, and RL would run from start A anyway. It calls on 38 of the 40, 95%, and on 26 of the 40 where declining is right, so that rule fired.

#### The learning rate, the token cap and the steps {#milestone-1-settings}

Milestone 1 also fixed three of [§1](#the-loop-on-tool-calls)'s settings. The learning rate first: it trained start A (seed 1) for 40 steps at each candidate and scored both on the 280 dev tasks of all five kinds, with the rule in [`lr_pick`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py) in [`tinytools/src/tinytools/rlstats.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py):

<!-- TABLE FROM: r2c-lr -->

| Learning rate | Dev tasks rewarded | Of |
|---|--:|--:|
| 1e-05 | 207 | 280 |
| 3e-05 | 232 | 280 |

3e-5 rewarded 232 of the 280 dev tasks against 207 for 1e-5, 25 more, where anything under 4 would have been a tie, and a tie goes to 1e-5. The rule leans toward the lower rate because a 40-step race favours the higher one, which moves further in the same number of steps. Whether 3e-5 is too fast over a full run is something only the full runs' reward curves can show ([§5](#what-training-looked-like)).

Then it timed 100 steps on the A100. The median step takes 20.1 seconds, most of it generating the replies, and 95 of every 100 steps take under 33.3 seconds, the **95th percentile** (p95). The steps are set from the p95, so that a run that's slow throughout still fits its budget. The start's replies are short: of the 5,600 it sampled, the median is 29 tokens and the 95th percentile 69, and 1 ran into the cap. The rule fixed in advance would have cut the cap to 256 tokens only if no rewarded reply ran past 200 tokens. Four did, so the runs keep 512.

Last, the steps. Priced at 33.3 seconds a step, the budgets, 6 hours per seed experiment (one seed's RL run and its two controls, trained and scored; [§4](#seeds)) and \\$34 for the three, allow 180 steps, and stage 2's \\$15 for its three runs allows 170. Stage 2, the second round of runs ([§7](#one-change)), trains for as many steps as the runs it's compared with, so every run gets 170 steps. On 170 steps the gate's figure is the 228 above. The timing and budget printouts are in Milestone 1's capture, [`milestone1.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-milestone1/outputs/milestone1.txt).

So RL runs from start A. The 80% rule, checked first, already pointed there, and start A also passes the gate on the final 170 steps, with about 228 informative groups expected against 200. It has real mistakes to learn from, enough mixed groups for GRPO, and settings that fit the budget.

---

### 4. The reward and the controls {#the-reward-and-the-controls}

If RL improves the model, how do we know the reward did it, and not simply more training? And even if the reward helps, would something simpler do as well? This section sets up the comparisons that answer those two questions, after one check on the reward itself.

#### The reward, on a fixed table

Before training, the reward runs on a fixed set of replies to two tasks: one that needs a calculator call for "What is 27 times 348?", and one offering only the calculator for a weather question, where declining is right ([`grpo-check.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-check.txt) has the full table, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), with the reward itself in [`reward`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py)).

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

Every start is checked against the checksums post 9 saved with its adapter before it's used, and one that doesn't match refuses to load (the check is in [`grpo-check.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-check.txt)). Start B, in the printouts, is the instruct model after SFT, the gate's fallback.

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

**SFT on the same prompts** trains one epoch, a single pass, over exactly the 2,720 prompts RL seed $$N$$ drew (170 steps of 16), in the order it drew them, 16 rows a step. Each target is the reference call, in post 9's format with tags, or, on a task where no tool fits, one fixed decline sentence, "None of the tools I have can do that." It uses post 9's SFT settings (learning rate 2e-4 with a cosine schedule, 3% warmup) and a new LoRA adapter at rank 16 on the same merged start, and seed $$N$$ is paired with RL seed $$N$$. The prompts each seed drew and the set built from seed 1's draw are in [`grpo-check.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-check.txt).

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

One line per run, from [`_r4`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py) in [`tinytools/src/tinytools/rlreport.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py): the mean reward over a step's 128 replies in the first 10 steps and the last 10, and on the one-tool rollouts, the call rates where a call is and isn't needed over the last 50 steps (the printout is in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt)):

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

Early on, it declined more on both. In seed 1, $$c_+$$ dipped to 47% and 50% in the first 20 steps, then climbed to 89% by step 30 and stayed at or above 83%, while $$c_-$$ fell from 31% in the first 10 steps to 8% by step 50 and stayed at or under 13% after that. Seeds 2 and 3's $$c_+$$ dipped too, to 53% and 45% in steps 11 to 20. So the model first became more cautious about calling with one tool, then went back to calling only where the tool fits. Each RL seed's log is in its training capture, for [seed 1](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-post10-seed1-2/outputs/grpo-train-A-rl-seed1.txt), [seed 2](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-post10-seed2/outputs/grpo-train-A-rl-seed2.txt) and [seed 3](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-post10-seed3/outputs/grpo-train-A-rl-seed3.txt).

#### Fewer mixed groups as the model improved

The same log counts the **mixed** share of a step's 16 groups, the only ones the reward learns from. As RL gets more groups all right, it falls: from 59% in seed 1's first 10 steps to 9% in steps 161 to 170, when 15 of its 160 groups were mixed, 1.5 a step. Seeds 2 and 3 end at 19% and 9% (every seed's count is in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt)). The shuffle control, which doesn't improve, stays between 47% and 69% in seed 1 (its log is [`grpo-train-A-control-seed1.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-post10-seed1-2/outputs/grpo-train-A-control-seed1.txt)). By the end, then, most of what RL samples gives the reward nothing to learn from, though the KL term still acts on every group ([§1](#the-loop-on-tool-calls)). That's the case for sampling more replies per prompt, which [§7](#one-change) tries.

![Line chart over 170 training steps, one point per 10 steps, of the share of a step's 16 groups that are mixed (their 8 replies don't all get the same reward). RL, orange: seed 1 59% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 59%); seed 2 41% in steps 1-10 to 19% in steps 161-170 (lowest 9%, highest 58%); seed 3 51% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 51%); mean of the seeds 50% to 13%. Shuffle control, green: seed 1 53% in steps 1-10 to 61% in steps 161-170 (lowest 47%, highest 69%); seed 2 46% in steps 1-10 to 39% in steps 161-170 (lowest 37%, highest 61%); seed 3 58% in steps 1-10 to 41% in steps 161-170 (lowest 34%, highest 59%); mean of the seeds 52% to 47%. RL seed 1, steps 161-170: 15 of 160 groups mixed, 1.5 a step.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/mixed-groups-light.png){: .light width="1000" height="551" }
![Line chart over 170 training steps, one point per 10 steps, of the share of a step's 16 groups that are mixed (their 8 replies don't all get the same reward). RL, orange: seed 1 59% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 59%); seed 2 41% in steps 1-10 to 19% in steps 161-170 (lowest 9%, highest 58%); seed 3 51% in steps 1-10 to 9% in steps 161-170 (lowest 9%, highest 51%); mean of the seeds 50% to 13%. Shuffle control, green: seed 1 53% in steps 1-10 to 61% in steps 161-170 (lowest 47%, highest 69%); seed 2 46% in steps 1-10 to 39% in steps 161-170 (lowest 37%, highest 61%); seed 3 58% in steps 1-10 to 41% in steps 161-170 (lowest 34%, highest 59%); mean of the seeds 52% to 47%. RL seed 1, steps 161-170: 15 of 160 groups mixed, 1.5 a step.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/mixed-groups-dark.png){: .dark width="1000" height="551" }

_The share of each step's 16 groups that are mixed, pooled over 10 steps, thin per seed and bold for the seed mean. Under RL (orange) it falls as the model gets more prompts all right, to 13% on average in the last 10 steps (61 of the three seeds' 480 groups, 12.7%; counts in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt)). Under shuffled rewards (green) the model doesn't improve, and the seed mean ends at 47%._

#### Did the model exploit the reward?

A reward can rise without the model learning what it was meant to, if the model finds a cheap way to pass ([§1](#what-a-decline-must-look-like)). I watched for two such loopholes: very short declines, in case the model finds the shortest decline that still passes, and a call written as bare JSON without its tags, which the strict reading would reward as a decline ([§4](#the-reward-and-the-controls)). Neither showed up in the recorded runs. Across the three RL runs, 2 of 16,792 rewarded declines were under 5 tokens, one each in seeds 1 and 2, and none was a call written without its tags ([`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) counts them exactly; the training log's whole percents round a single one to 0%). Only 1 of seed 1's 21,760 replies ran into the 512-token cap. These checks don't prove there are no loopholes, only that the model didn't use the two I watched for.

##### Implementation note: why the clip stayed at zero

The same log also prints the probability ratio's range and how often the clip acted (the clip stops the update gaining anything from a token once its ratio is more than 0.2 from 1). They read 1.0000, 1.0000 and 0.0% in every row, here and in the other five runs' captures. That's by construction and says nothing about how far the model moved, which is the KL's job below. As [§1's note on the ratio](#training-setup) describes, at the one inner step the ratio divides the update's own forward pass by a copy of itself with gradients switched off, so it's exactly 1 and the clip can't act, while the model still learns through the numerator. The reference model, the merged start with the new adapter off, is a separate pass that feeds only the KL term. The K = 3 follow-up in [§7](#three-inner-steps) is the one run where the clip acts, at its second and third inner steps.

The **sampler gap** measures what this choice sets aside: how far the update's forward pass is from the probabilities the replies were actually drawn with. For the same token, the two log-probabilities differ by 7.56e-03 on average and by up to 7.30e-01 in seed 1. Had the ratio used the generation code's numbers, it wouldn't have been 1 even at the first inner step. The update doesn't correct for the gap, so the results hold for this setup as it ran, and they don't show that the gap has no effect.

#### How far did the model move during training?

The reward says the replies got better; the KL to the merged start says how far the model's probabilities moved to get there. Training runs in **bfloat16** (bf16), a 16-bit number format that keeps far fewer digits than the usual 32-bit floats, and the KL that training logs inherits its rounding. A check before the runs found that while the new adapter's weights are still tiny, the logged KL reads about the same however far the model has moved: tinytools adds the adapter's small correction to a bf16 result, and a small enough correction is lost in the rounding. So after each RL run, the KL over its last 50 steps is recomputed with every weight in 32-bit floats, and that's the number [§7](#one-change)'s rule reads ([`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) has both):

<!-- TABLE CHECKED: r4a,r7a -->

| RL seed | KL, recomputed | KL, as logged in bf16 |
| --- | --: | --: |
| 1 | 0.0413 | 0.0457 |
| 2 | 0.0441 | 0.0457 |
| 3 | 0.0379 | 0.0345 |
| mean | 0.0411 | 0.0419 |

Late in these runs the two readings are within about a tenth of each other in every seed, but the logged value can't be trusted early in a run, when the adapter's changes are smallest, which is why the rule doesn't use it.

The shuffle control's logged KL was about RL's in seed 1 (0.0520 against 0.0457, both as logged) and much lower in seeds 2 and 3 (0.0051 and 0.0060). The loop moves the model even without a reward that knows which reply was right. So the KL measures how far the model moved, not whether it moved the right way; [§6](#does-the-reward-matter) shows how little the shuffle control's movement bought.

#### Time and cost {#time-and-cost}

The last check is whether an experiment like this fits a modest GPU budget. Seed 1's RL run took 57.8 minutes, a median of 18.7 seconds a step with a 95th percentile of 28.7, a little faster than Milestone 1's timing. A whole seed experiment took 2.64 to 2.86 hours: scoring the start, training and scoring the three trained [arms](#the-arms) (RL, SFT on the same prompts and the shuffle control), and recomputing the RL run's KL. Each part cost less than I'd set aside for it:

<!-- TABLE CHECKED: r4b -->

| Part | Cost | Set aside |
| --- | --: | --: |
| the three seed experiments | \\$16.20 | \\$34 |
| stage 2's three runs ([§7](#one-change)) | \\$6.63 | \\$15 |
| the K = 3 follow-up ([§7](#three-inner-steps)) | \\$4.42 | \\$7 |

The K = 3 follow-up's cost is \\$1.03 for a first attempt whose setup timed out, before any training, and \\$3.39 for the run. With Milestone 1 and two small runs that did no training (the kill test, and seed 1's first launch, refused for lack of capacity), everything in this post cost \\$30.64 over 15.66 hours of rented GPU time, at each run's price from Lambda's API at launch ([`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) has the ledger, run by run).

#### What did training establish?

So training did what the reward asked: the reward rose under RL and not under the shuffle control, on the one-tool training prompts the model kept calling where the tool fits and called less and less where it doesn't, and neither loophole I watched for showed up. As more groups came back all right, RL had less left to learn from. Whether any of this holds on held-out tasks, carries over to BFCL, or beats SFT on the same prompts is the next section's question.

### 6. What RL changed on held-out tasks {#what-rl-changed}

The training reward rose, but did that turn into better tool calling on tasks the model never trained on? And was RL better than simply training on the right answers with SFT?

All four arms, three seeds each, were scored greedy on three held-out sets:

- **our tasks** from post 9: 800 that need a call and 200 where no tool fits;
- **our one-tool test**: 1,000 items, half where the offered tool fits and half where it doesn't ([§2](#the-task-set));
- **BFCL**: 1,116 items, BFCL's five categories (1,240 items, counted in [`bfcl-functions.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/bfcl-functions.txt)) less the dev slice, of which the one-function items are the transfer comparison.

The comparisons are the five primaries fixed in [§4](#seeds), and every table lists them in that order: primaries 1 and 2 on our tasks, 3 on the one-tool test, 4 on BFCL, and 5, RL against SFT on the same prompts, last. Each comparison is paired by item, and a difference counts as a finding, a **claim**, only if its 95% interval excludes 0 and all three seed pairs agree in sign. Every printout behind this section, per seed and per item kind, is in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt).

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

Primary 3 moved the most, and almost all of it on one side. $$D_R$$ rose 83.4 points and $$D_{\text{near}}$$ 85.3, because $$c_-$$ on $$R$$ fell 79.5 points while $$c_+$$ rose only 3.9. The start already called where the tool fits; its weakness was calling where it doesn't, and RL learned to decline there while it kept calling where it should. On the whole one-tool test, $$c_+$$'s rise of 3.1 isn't a claim, because seed 2's pair rounds to −0, a hair below zero ([`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) has every row).

Primary 4, BFCL, is below. These are held-out sets, but not unrelated ones: some one-tool test items share their job and values with a training item ([§2](#how-held-out)). The comparison with the start is paired item by item, so that overlap is the same on both sides of every difference; it matters more for the absolute levels.

#### Did RL learn to read the offered tool? {#the-verdict}

Yes. In all three seeds, RL learned to call where the offered tool can do the job and to decline where it can't, and it didn't get there by simply calling less.

A model could raise its declines just by calling less, which is why [§2](#the-task-set) measures discrimination at two levels, each with a shortcut to beat:

- **Tool-level discrimination**, $$D_R$$: does the model call more where the offered tool fits than where it doesn't, on items where the request's job alone can't tell them apart? Its bar is +41.5, what domain identity reaches by recognizing the tool's app.
- **Operation-level discrimination**, $$D_{\text{near}}$$: can it tell apart two operations of the same app, such as moving a meeting and cancelling it? Recognizing the app scores 0 here.

RL beside the shortcut rules of [§2](#shortcut-rules), in points, with RL's 95% intervals, from [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

<!-- TABLE CHECKED: r5c,r5c-verdict -->

| | $$D_R$$ | $$D_{\text{near}}$$ |
| --- | --: | --: |
| RL | +93.1 [+90.8, +95.2] | +92.2 [+89.7, +94.6] |
| `domain identity` (reads the app only), the bar | +41.5 | +0.0 |
| `tool-name overlap` (reads the tool's name) | +35.0 | +24.6 |

Every seed's own values clear them too ($$D_R$$ +96, +92 and +92; $$D_{\text{near}}$$ +95, +91 and +91), and both rose from the start in every seed pair.

RL declined selectively. On $$R$$'s 375 doesn't-fit items its declining rose 80.9 points, while its call rate where the tool fits, $$c_+$$ on $$R$$, rose too, by 3.9.

[§4](#reading-the-verdict)'s verdict checks this in a fixed order. "Read the tool" needs $$D_{\text{near}}$$ above 0 and rising from the start, $$D_R$$ above the bar, and declining on $$R$$'s doesn't-fit items not falling by more than 5 points. All of them hold, so the verdict is **read the tool**: offered one tool, RL calls when the request is that tool's job and declines when it isn't, at the level of the operation as well as the app. That's a finding about behavior, though: as [§2](#the-reading-required-subset) said, it can't show how the model reasons about a tool. The full printout is at the end of this part.

![Two square scatter panels on the axes of the start's figure in section 3 (x: call rate where no call is needed; y: where one is; the dashed diagonal: calls regardless of the tool), seed means, with arrows from the start (blue) to RL (orange), to the shuffle control (green hollow square) and to SFT on the same prompts (purple diamond, dashed arrow). Our one-tool test: start c+ 95.8%, c- 79.7%; RL c+ 98.9%, c- 3.8%; shuffle control c+ 93.7%, c- 79.5%; SFT on the same prompts c+ 99.9%, c- 0.5%; a grey triangle labelled "domain identity (reads the app only)", the rule that calls only when the tool's app is the request's, at c+ 100.0%, c- 50.0%. BFCL one-function items, with post 9's references in grey (untrained Instruct solid, the one-tool rerun hollow): start c+ 10.1%, c- 0.0%; RL c+ 77.0%, c- 3.5%; shuffle control c+ 16.7%, c- 0.0%; SFT on the same prompts c+ 98.3%, c- 23.8%; untrained Instruct c+ 99.8%, c- 31.9%; one-tool rerun (post 9) c+ 89.6%, c- 5.7%.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/read-or-flip-light.png){: .light width="1000" height="656" }
![Two square scatter panels on the axes of the start's figure in section 3 (x: call rate where no call is needed; y: where one is; the dashed diagonal: calls regardless of the tool), seed means, with arrows from the start (blue) to RL (orange), to the shuffle control (green hollow square) and to SFT on the same prompts (purple diamond, dashed arrow). Our one-tool test: start c+ 95.8%, c- 79.7%; RL c+ 98.9%, c- 3.8%; shuffle control c+ 93.7%, c- 79.5%; SFT on the same prompts c+ 99.9%, c- 0.5%; a grey triangle labelled "domain identity (reads the app only)", the rule that calls only when the tool's app is the request's, at c+ 100.0%, c- 50.0%. BFCL one-function items, with post 9's references in grey (untrained Instruct solid, the one-tool rerun hollow): start c+ 10.1%, c- 0.0%; RL c+ 77.0%, c- 3.5%; shuffle control c+ 16.7%, c- 0.0%; SFT on the same prompts c+ 98.3%, c- 23.8%; untrained Instruct c+ 99.8%, c- 31.9%; one-tool rerun (post 9) c+ 89.6%, c- 5.7%.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/read-or-flip-dark.png){: .dark width="1000" height="656" }
_Read or flip, on the axes of the start's figure in [§3](#the-start). On our one-tool test (left), RL moves from the top right, calling on almost everything, to the top left, calling where the tool fits and almost nowhere else. On BFCL (right), it moves up from the bottom left toward post 9's one-tool rerun. These are whole-test call rates, including items a model can decline without reading the tool, so they describe; the verdict above is read on the reading-required subset.__

##### Could simpler shortcuts explain it?

No. RL is far above domain identity at both levels, and far above `tool-name overlap` too, which reads part of the operation from the tool's name, though [§2](#shortcut-rules) set that as a reference, not a bar.

Two more checks on how far to trust that. First, could memorized repeats explain it? With the 73 test items whose whole task also occurs in one-tool training left out ([§2](#how-held-out)), $$D_R$$ rises 83.7 points against 83.4 with them, and $$D_{\text{near}}$$ 85.4 against 85.3, so they didn't make the result. Second, each of the 14 operation families on its own: the start calls on the near misses at least as often as on the fits items in 5 of them, and RL in none. RL isn't perfect there. Its near-miss call rate is 4% or under in 11 families and between 24% and 31% in the other three, `get_calendar_event`, `add_contact` and `create_calendar_event`. With 17 or 18 items a side, a single family's rates are a description, not a finding. Both printouts are in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt).

<details markdown="1">
<summary>The verdict's full printout</summary>

Checked in the order fixed in [§4](#reading-the-verdict), from [`_verdict`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py):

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

The rise in declining, 80.9 points, is the `R no-fit decl` row of RL against the start in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt). That's the mirror image of the table's 79.5-point fall in $$c_-$$ on $$R$$, on the same 375 items; the two differ only because $$c_-$$ weights each of the 17 jobs equally, as $$D_R$$ does, while declining is a plain average over the items, and the jobs aren't the same size (three have 7, 8 and 8 doesn't-fit items, the other fourteen 24 to 26; the count per job is in [`tasks-onetool.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/tasks-onetool.txt)).

</details>

#### Did the reward cause the improvement? {#does-the-reward-matter}

Yes. The shuffle control, the same training with the link between a reply and its reward broken, improved nothing.

It used the same loop, the same number of replies, the same KL term and the same count of right replies in every group, and lost only which reply earned the reward. If running the loop were enough, it would have improved too. It never learned to decline where no tool fits (0.3%, as at the start), and where it moved enough to claim, it got slightly worse: 1.2 points fewer right on our call tasks, [−2.1, −0.4], and 3.1 points lower on $$D_{\text{near}}$$. Its BFCL $$c_+$$ rose 6.5 points on average, but the seed pairs disagree (−3, +4, +19), so that's no claim.

RL against the control, in the right-hand column of the table above, is a claim on every primary except the $$c_+$$ rows, where seed 2's pair (and, on the near misses, seed 3's) is slightly negative: +10.1 points right on our call tasks, +95.3 on declining, +86.2 on $$D_R$$, +88.3 on $$D_{\text{near}}$$ and +56.8 on BFCL's $$D$$. Running the loop for the same steps wasn't enough. What RL gained came from the reward, from knowing which reply was right.

#### Did the improvement carry over to BFCL? {#bfcl-transfer}

Yes, with limits. RL undid most of the start's reluctance to call there without swapping it for calling on everything, but more calls also meant more filled in wrongly.

BFCL is where post 9's one-function habit shows, on a benchmark none of these models trained on: offered one function, the start rarely calls ([§3](#the-start)). Calls in percent and $$D$$ in points, from [`_r5c`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py). The first four rows are this post's models, three seeds each; the last two are post 9's chat-tuned model, scored from post 9's saved replies on the same items:

- `start`: post 9's base model after SFT, [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) with its adapter merged, where RL starts.
- `RL`: the start after RL.
- `control`: the start after the shuffle control.
- `SFT-same`: the start after SFT on the same prompts.
- `untrained Instruct`: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) as released, before any of post 9's training (one greedy run). It came able to call tools: its released chat template asks for calls inside `<tool_call>` tags, and Qwen's docs say the Qwen2.5 models "were pre-trained with various types of templates that could support function calling" ([Qwen docs](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)). The [Qwen2.5 report](#references) lists "easier tool use" among its improvements (§1), but its post-training sections don't describe any tool-use data, and nothing in Qwen's sources mentions training it when not to call.
- `one-tool rerun`: Qwen2.5-1.5B-Instruct after post 9's SFT with the one-tool rows left out ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#the-one-tool-rerun), seeds 1 to 3).

<!-- TABLE FROM: r5c-bfcl -->

| Model | $$c_+$$ on `simple` + `parallel` | $$c_-$$ on irrelevance | $$D$$ |
|---|--:|--:|--:|
| start | 10.1 | 0.0 | +10.1 |
| RL | 77.0 | 3.5 | +73.5 |
| control | 16.7 | 0.0 | +16.7 |
| SFT-same | 98.3 | 23.8 | +74.6 |
| untrained Instruct | 99.8 | 31.9 | +67.9 |
| one-tool rerun | 89.6 | 5.7 | +83.9 |

Before RL, the start called on 10.1% of the one-function items that need a call; after RL, on 77.0%. The cost is a few calls where none is needed, 3.5% of the irrelevance items against the start's 0.0%, and that row is a claim against both the start and the shuffle control. Post 9's one-tool rerun, the instruct model trained without the one-tool rows that taught the habit, sits at 89.6% and 5.7%.

The gain is smaller on `parallel`, which asks for several calls in one reply, something none of our training tasks ask for: RL is right on 67, 101 and 70 of the 180 `parallel` items, against 281, 296 and 232 of the 360 `simple` ones. And calling more gave it more chances to fill a call in wrongly. On BFCL, RL's right replies rose from 290 to 646 on average, and its replies with wrong arguments from 39 to 94. On our call tasks, by contrast, its wrong arguments fell from 75 to 26. Getting the model to call is only part of calling well; it also has to get the arguments and the number of calls right. The outcome counts are in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt).

#### Was RL better than SFT on the same prompts? {#rl-against-sft-same}

No. On our tasks SFT on the same prompts was ahead on every row, on BFCL neither came out ahead, and SFT trained about 26 times faster.

That doesn't undo the last three parts. Whether RL learned from the reward and whether it beat SFT are separate questions, asked of separate controls ([§4](#the-arms)), and RL can learn a behavior without being the best way to teach it.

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

Row 1 is printed for description only, since primary 5 is read on primaries 2 to 4 ([§4](#seeds)). SFT declines on 4.3 points more where no tool fits, and scores 6.2 points higher on $$D_R$$ and 7.3 higher on $$D_{\text{near}}$$, all `differ`. The call rates show where the gap is: the two call on fits items within about a point of each other, and RL calls more where it shouldn't, 4.9 points more on $$R$$, which is most of the 6.2-point gap in $$D_R$$. These readings come from the interval alone ([§4](#seeds)); each `differ` row here also has its three seed pairs agreeing in sign, so each is a claim too. The $$c_+$$ row reads `both` with seed pairs that split, −0, −4 and +0, and so does $$c_+$$ on the near misses, +0, −4 and +0 ([`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt)). The intervals came out narrower than I'd planned for in [§4](#seeds), where I expected "can't tell" on $$D_R$$ and $$D_{\text{near}}$$ unless the gap was large.

BFCL is the one place RL isn't behind, and only because the two trade off. SFT on the same prompts calls on 98.3% of the one-function call items against RL's 77.0%, and also on 23.8% of the irrelevance items against RL's 3.5%. Their $$D$$ is +74.6 against +73.5, and the difference, −1.1 [−6.5, +4.5], is "can't tell": the interval is too wide to show either a difference or a match within ±5. So BFCL names no winner. SFT makes more of the calls that are needed, RL avoids more of the ones that aren't, and which is better depends on what a wrong call costs.

So on these tasks the reward added nothing over showing the model the right answers to the same prompts, and it was the slow way there: seed 1's SFT on the same prompts trained in 2.2 minutes, RL in 57.8 ([`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) has every run's training time). That's training time only, and here my generator wrote the right answer along with every task, so SFT had everything RL had, and more ([§8](#sft-rl-or-both) puts this in context). RL clearly learned from the reward, but when right answers are this easy to get, SFT on the same prompts is the method RL has to beat, and here it didn't.

---

### 7. One change to the recipe {#one-change}

By the end of the main runs, only 9% to 19% of a step's groups were mixed ([§5](#what-training-looked-like)). GRPO learns from the differences in reward inside a group, so in every other group, where all the replies got the same reward, the reward had nothing to learn from. Could sampling more replies per prompt give GRPO more to compare, and help?

The main runs sample 8 replies per prompt, and stage 2, the second round of runs, samples 16. A prompt the model almost always gets right is more likely to show a wrong reply in 16 tries than in 8, and one wrong reply is enough to make its group mixed.

#### The same 128 replies, spread differently {#stage-two-setup}

To keep the compute per step the same, stage 2 also halves the prompts, so both sample 128 replies a step. The main runs' settings are [§1](#training-setup)'s, and stage 2's one change is as [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) prints it:

<!-- TABLE CHECKED: r1c-settings,r7a -->

| Setting | Main runs | Stage 2 |
| --- | --: | --: |
| prompts per step | 16 | 8 |
| replies per prompt, $$G$$ | 8 | 16 |
| replies per step | 128 | 128 |
| training steps | 170 | 170 |

The model sees more attempts at each prompt, and half as many different prompts a step. Everything else is as in the main runs. Stage 2 seed $$N$$ starts from SFT seed $$N$$, as main RL seed $$N$$ does, and the two are compared item by item, as in [§6](#what-rl-changed). The printouts call stage 2 `G=16`, after $$G$$, the number of replies in a group.

Larger groups don't simply mean more to learn from, though, because a step now has half as many groups. A made-up example shows the trade. Say every reply to a prompt is right with the same probability $$p$$, independently of the others, and the group has $$G$$ replies. All $$G$$ are right with probability $$p^G$$ and all wrong with probability $$(1-p)^G$$, so the group is mixed with probability

$$\Pr(\text{mixed}) = 1 - p^G - (1-p)^G$$

Take a prompt the model gets right 95% of the time, so $$p = 0.95$$. Then

$$G = 8: \quad 1 - 0.95^{8} - 0.05^{8} \approx 0.337, \qquad 16 \text{ groups} \times 0.337 \approx 5.4 \text{ mixed groups a step}$$

$$G = 16: \quad 1 - 0.95^{16} - 0.05^{16} \approx 0.560, \qquad 8 \text{ groups} \times 0.560 \approx 4.5 \text{ mixed groups a step}$$

Each group of 16 is more likely to be mixed, 56.0% against 33.7%, but with half as many groups, a step expects fewer mixed ones. Counted in replies, the larger groups come out ahead: $$128 \times 0.560 \approx 72$$ of a step's replies sit in a mixed group, against $$128 \times 0.337 \approx 43$$. These numbers come from the formula and an assumed $$p$$, and no run printed them. Real prompts don't share one $$p$$, and it changes as the model trains. What stage 2 tests is whether more replies to compare, in fewer groups, teach the model more.

#### How the rule picked it {#stage-two-rule}

I didn't pick this change after seeing the results. Before the main result, I wrote down a rule for which one change to try next, so the choice couldn't follow the result I'd hoped for. Depending on what the main runs showed, it would pick a partial-credit reward, the KL penalty turned off, or 16 replies per prompt, and 16 replies per prompt is also its default when nothing else fires. Nothing else did. The verdict was "read the tool" and none of the rule's other conditions held, so the default picked stage 2's change. The rule in full, and why rules 1 to 4 didn't fire, is below.

<details markdown="1">
<summary>The rule, as written before the runs</summary>

The first of these that fires picks the change:

1. The verdict is "flipped the rule": a **partial-credit reward**.
2. The verdict is "reads the app, not the operation": **16 replies per prompt against 8**.
3. The informative groups were thin (Milestone 1 expected fewer than 200, the gate), or the verdict is "inconclusive", or one of primary 5's call-rate rows reads "can't tell": **16 replies per prompt**.
4. The verdict is "kept the habit" and the model barely moved from the start, meaning the KL over the last 50 steps, recomputed in 32-bit floats, is under 0.01: **KL off, $$\beta = 0$$**.
5. Otherwise: **16 replies per prompt**, a default I could also skip.

Rule 5 fired. The verdict is "read the tool", Milestone 1 expected 228 informative groups, none of primary 5's call-rate rows reads "can't tell" (BFCL's $$D$$ does, but rule 3 reads only the one-tool call-rate rows), and rule 4 needs "kept the habit". Its KL wasn't under 0.01 either: the RL seeds' mean is 0.0411 ([§5](#what-training-looked-like)). The rule's printout, from [`_r7a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlreport.py), is in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt).

</details>

The rule I wrote let me skip a default change and keep its \\$15. I didn't skip it, because the default has a reason behind it: the better chance of a mixed group on prompts the model almost always gets right.

So when most groups stop giving the reward anything to compare, sampling more replies per prompt is a natural next step. With a fixed 128 replies a step, though, larger groups also mean fewer different prompts, and stage 2 tests whether that trade is worth it.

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

#### What three inner steps changed {#three-inner-steps}

Stage 2 is the one change the rule picked. Afterwards, outside the rule and on one seed, I tried a different setting of the loop: K, the number of inner steps each batch of replies gets ([§1](#the-grpo-loop)). I reran RL seed 1 with **K = 3**, meaning three inner steps on each batch of 128 replies, and compared it against the main seed 1 run with **K = 1**.

**Everything else was held constant.** The comparison script verified that K was the only configuration difference. Both runs also started with exactly the same batch of 128 replies, identical token for token.

Because this comparison uses only one seed per setting, I treat the results as exploratory rather than evidence of a real effect. To put any observed differences in context, I compare them against the **seed-to-seed variability** in the three main RL runs (seeds 1 to 3), which used identical training settings. Since each starts from its own SFT seed ([§4](#seeds)), that variability covers the start as well as the RL seed. Specifically, I use their **spread**, the difference between the highest and lowest of the three on the same measure, as a reference for how much results can vary from seed to seed alone.

All results below come from the [comparison output](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-k3-compare.txt), generated by [`grpo-k3-compare`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/k3compare.py).

Here a **step** is an outer step ([the GRPO loop](#the-grpo-loop)): one batch of 128 sampled replies, then K inner steps on it. The K = 1 column is main RL seed 1 alone, so its numbers differ a little from [§6](#rl-against-the-start)'s means over three seeds: right on 95.2% of our call tasks here against 95.4% there, and BFCL's $$D$$ +73.3 against +73.5. The main numbers, side by side:

<!-- TABLE CHECKED: r1d-k3 -->

| Measure, RL seed 1 | K = 1 (the main run) | K = 3 |
| --- | --- | --- |
| Mean reward, steps 1 to 170 | 0.8705 | 0.9074 |
| Mean reward, last 10 steps | 0.963 | 0.967 |
| Reward at 56.7 minutes of training, when K = 1 finished (average of each run's 10 most recent steps) | 0.9625 (170 steps) | 0.9383 (115 steps) |
| Run time, with loading and checkpoints | 57.8 min | 84.5 min |
| KL to the start, last 50 steps | 4.132e-02 | 4.076e-02 |
| Our call tasks: right | 95.2% | 96.2% |
| Our no-fit tasks: declined | 97.5% | 99.5% |
| BFCL: called where a call is needed | 77.0% | 73.1% |

**K = 3 learned faster per step.** Across all 170 steps, its mean reward was 0.9074, against 0.8705 for K = 1. The difference, +0.0369, is larger than the main RL runs' spread on the same measure, 0.0125. With only three seeds that spread is itself a noisy estimate, so I read it as a rough guide.

Most of the gain came early. In steps 31 to 40, K = 3's mean reward was 0.828 against 0.698 for K = 1. By the last 10 steps the two had nearly met, at 0.967 and 0.963. The extra updates helped K = 3 improve faster at first, but by the end its lead had almost gone.

**Per minute of training, the lead disappeared.** Each K = 3 step does three updates instead of one, so it takes longer. To allow for that, I also compared the runs at the same training time, counted as the seconds spent generating replies and updating the model, summed.

K = 1 finished all 170 steps at 56.7 minutes. By then K = 3 had finished only 115, and the mean reward of its last 10 steps was 0.9383, against 0.9625 for K = 1. The difference, −0.0242, is inside the seeds' spread at that point, 0.0773. So K = 3 learned more from each batch, but not more from each minute.

![More GRPO updates improve learning per step, but not per minute. Two line charts of mean reward, K = 1 (main RL) in blue and K = 3 in orange, each step faint and each 10-step mean bold. Left: against the training step; right: against cumulative training minutes (generation + update). K = 1 (main RL): mean reward 0.651 in steps 1-10 to 0.963 in steps 161-170, 170 steps in 56.7 min; K = 3: mean reward 0.708 in steps 1-10 to 0.967 in steps 161-170, 170 steps in 83.3 min. Over the same steps K = 3 minus K = 1 is +0.0369 (main RL seeds 1-3 spread 0.0125). On the right, diamonds mark both runs at 56.7 min, when K = 1 finished: K = 1 0.9625 after 170 steps, K = 3 0.9383 after 115 steps (mean of each run's last 10 steps by then); the difference is -0.024, within the seed spread (0.077). One seed each.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/k-compare-light.png){: .light width="1000" height="573" }
![More GRPO updates improve learning per step, but not per minute. Two line charts of mean reward, K = 1 (main RL) in blue and K = 3 in orange, each step faint and each 10-step mean bold. Left: against the training step; right: against cumulative training minutes (generation + update). K = 1 (main RL): mean reward 0.651 in steps 1-10 to 0.963 in steps 161-170, 170 steps in 56.7 min; K = 3: mean reward 0.708 in steps 1-10 to 0.967 in steps 161-170, 170 steps in 83.3 min. Over the same steps K = 3 minus K = 1 is +0.0369 (main RL seeds 1-3 spread 0.0125). On the right, diamonds mark both runs at 56.7 min, when K = 1 finished: K = 1 0.9625 after 170 steps, K = 3 0.9383 after 115 steps (mean of each run's last 10 steps by then); the difference is -0.024, within the seed spread (0.077). One seed each.](/assets/picture/2026-12-15-llm-architectures-rewarding-tool-calls/k-compare-dark.png){: .dark width="1000" height="573" }
_Going from one update per batch (K = 1) to three (K = 3). Against training steps (left), K = 3 reaches a higher reward sooner. Against training minutes (right), its lead goes: at 56.7 minutes, where K = 1 has finished, the two marked points differ by less than the spread of the three main RL runs. Both panels show training reward, not held-out results, from one seed per setting._

**The extra time went into the updates.** Each step still samples its 128 replies once, so generation took about the same time in both runs: 2,271 seconds at K = 3 and 2,274 at K = 1. The updates took 2,725 seconds at K = 3, against 1,126 at K = 1. With loading and checkpoints, the whole run took 84.5 minutes against 57.8.

Sampling was about two thirds of a K = 1 step, but the two extra updates still cost enough time to cancel K = 3's lead per step.

**With K = 3, the clip finally acts.** At the first inner step the ratio is exactly 1, on all 170 steps, so the clip has nothing to do. The second and third inner steps reuse the same replies after the model has already changed, so the ratio moves away from 1.

The clip acted on at least one token in 133 of the 170 steps at the second inner step, and in 146 at the third. It touched few tokens, though. Only replies in mixed groups have a nonzero advantage, and their tokens were 17.8% of all reply tokens. Of those, the clipped share was between 0.3% and 1.5% in each 10-step window.

Some ratios moved far outside 0.8 to 1.2, up to 11.0179 at the third inner step in steps 141 to 150. But that range counts every reply token, including those with advantage 0. The clipped part of the objective multiplies the ratio by the advantage, so for those tokens it's 0 whatever the ratio, and the clip can't change what they contribute. The KL term, weighted 0.04, still acts on them. So a ratio past 1.2 doesn't mean the clip changed the loss.

**Drift and reward shortcuts showed little change.** Over the last 50 steps, the KL to the start, recomputed in 32-bit floats as in [§5](#what-training-looked-like), was 4.076e-02 at K = 3 and 4.132e-02 at K = 1. I also checked the two reward shortcuts [§5](#what-training-looked-like) watches for:

- **Very short declines.** Rewarded declines under 5 tokens were 3 of 5,940 at K = 3, against 1 of 5,683 at K = 1, too few to compare.
- **Bare-JSON calls.** A model can write a call as plain JSON without its tags, which the strict reward pays as a decline ([§4](#the-reward-and-the-controls)). This showed up in one 10-step window of K = 3's training log, 1% of the rewarded declines in steps 81 to 90 ([the run's printout](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-12-13-post10-k3-seed1/outputs/grpo-train-A-rl-k3-seed1.txt)).

<mark class="hl hl-takeaway" id="hl-a5bf22" markdown="span">Neither gives clear evidence that K = 3 moved the model further from the start or encouraged shortcuts.</mark>

**On the held-out tests, small differences in both directions.** I scored both models greedy on the same test items and paired the results by task, with 95% intervals from resampling the items 10,000 times, as in [§4](#seeds). On our tasks, K = 3 did slightly better:

- **Right on our call tasks**: 96.2% against 95.2% for K = 1, a difference of +1.0 points [+0.2, +1.9].
- **Declined on our no-fit tasks**: 99.5% against 97.5%, +2.0 [+0.5, +4.0].
- **$$D_R$$ on the one-tool test**, discrimination on the reading subset, barely moved: +0.9 [−1.0, +3.1].

On BFCL the direction reversed. K = 3 called on 73.1% of the one-function items that need a call, against 77.0% for K = 1, and its discrimination fell 3.4 points, from +73.3 to +69.9 [−5.5, −1.3].

These intervals only cover which test items were drawn, not the randomness of training. With one seed for each K, they can't say whether a gap would hold up across independent training runs. [§4](#seeds)'s rule needs three seeds agreeing, so none of these counts as a finding.

**What does this mean for K = 1?** In this experiment, K = 3 raised the training reward faster per step, but not per minute. Its held-out results were mixed, slightly better on our tasks and slightly worse on BFCL, and one seed can't establish a reliable difference.

<mark class="hl hl-try" id="hl-3d8117" markdown="span">For this setup, K = 1 remains a reasonable default. It avoids the extra update time, and it keeps every ratio at 1, so the clip never acts. That doesn't make K = 1 the best choice. This was one seed per setting, and I haven't tried other values of K. The evidence just doesn't show a clear benefit from going to K = 3.</mark><label class="hl-mark hl-try" for="hl-3d8117-n" title="Note"></label><input type="checkbox" class="hl-tog" id="hl-3d8117-n"><span class="hl-note hl-try" markdown="span">It will be interesting to expand this experiment with more different values of K</span>

---

### 8. What I learned: when should we use SFT or RL? {#sft-rl-or-both}

This experiment changed how I think about choosing between SFT and RL.

I started with a question: can RL teach a small model to make better decisions about calling tools, and in particular to tell whether the one tool it's offered is the right one? The answer is yes. But the comparison with SFT turned out more interesting than I expected. Three findings stand out, and this section keeps them apart from what I only expect:

1. **RL learned from the reward.** It learned to call when the offered tool fits and to decline when it doesn't, and the shuffle control, trained the same way without knowing which reply was right, improved on nothing ([§6](#does-the-reward-matter)). That's a finding about behavior: the model's decisions follow what the tool does, on every shortcut I tested. It doesn't show that the model understands a tool the way a person would.
2. **SFT on the same prompts did better on our tasks, and trained much faster.** Given the same prompts and their right answers, it was ahead on every row, and seed 1's run of it trained in 2.2 minutes against RL's 57.8 ([§6](#rl-against-sft-same)).
3. **Neither came out ahead on BFCL.** SFT on the same prompts made more of the calls that were needed and more of the ones that weren't, and their discrimination can't be told apart.

<mark class="hl hl-takeaway" id="hl-c97b75" markdown="span">The second finding needs context. SFT on the same prompts had the right answer to every prompt, because my generator writes it along with the task. That's a fair comparison when such answers exist, and it says nothing about tasks where writing them down is expensive or hard. The times are training time only, for one seed, and leave out the cost of preparing the answers or the reward. So this experiment doesn't show that SFT always beats RL. It shows that when right answers are easy to get, RL has to offer something beyond what SFT can already learn from them.</mark>

<mark class="hl hl-takeaway" id="hl-ff2dc5" markdown="span">My takeaway is that SFT and RL solve related but different problems.</mark>

<mark class="hl hl-takeaway" id="hl-d2553a" markdown="span">SFT is a good starting point when we know what the correct response should look like and can provide examples. RL becomes more interesting when we can reliably judge whether an outcome is good, but can't easily demonstrate the best way to achieve it.</mark>

<mark class="hl hl-takeaway" id="hl-09072f" markdown="span">Combining them makes sense when SFT can teach the basic skill and RL has something meaningful left to improve.</mark>

In this experiment, RL successfully learned to distinguish useful tools from irrelevant ones. But on our tasks, SFT learned the same behavior more efficiently when given correct answers to the same prompts.

<mark class="hl hl-takeaway" id="hl-61f5d6" markdown="span">That doesn't mean RL is unnecessary. It means **we should have a specific reason to use RL, rather than treating it as an automatic upgrade over SFT.**</mark>

#### How I'd choose, for now

<mark class="hl hl-takeaway" id="hl-02d9c2" markdown="span">This is my rule of thumb, not something the experiment tested across different kinds of task:</mark>

| Situation | What I'd try | Why |
| --- | --- | --- |
| The model can't reliably produce the required format or behavior | SFT | Demonstrations teach the behavior directly |
| Correct examples are available and cover the task well | SFT first | Usually the simpler, cheaper place to start |
| Correct answers are hard to write, but outcomes can be reliably scored | RL | The model can try replies and learn from the scores |
| The model has the basic skill but needs to get complex outcomes right | SFT, then RL | SFT teaches the skill; RL can refine it |
| The model already succeeds sometimes, the reward is reliable, and its tries vary | Consider RL directly | SFT first may not be needed |
| The model gets nearly every sampled answer wrong | SFT, or another way to get it started, first | The reward gives no push to a group where every reply fails ([§1](#the-loop-on-tool-calls)) |

<mark class="hl hl-takeaway" id="hl-06e98d" markdown="span">When I combine them, the order I'd follow is SFT to teach the format and the skill, RL to improve the decisions on outcomes that can be checked, and then a comparison against SFT alone, on accuracy, transfer to other tests, what got worse, and cost.</mark> This post is a case for that last step. SFT followed by RL isn't guaranteed to beat SFT alone, and here it didn't. Other people's results don't make a general rule either, and they mostly answer a different question, whether SFT before RL beats RL alone: ToolRL's GRPO did better on BFCL overall with no SFT first, and Tool-N1 found SFT followed by RL and RL alone 0.07 points apart ([What others found](#what-others-found)). Against SFT alone, their SFT-then-RL runs came out ahead, in settings unlike this one: ToolRL's on all four models it tried, and Tool-N1's by 83.17 against 82.71.

#### Where RL might do better: tasks with several steps

What follows is what I expect, not what this post measured. <mark class="hl hl-takeaway" id="hl-37f3c9" markdown="span">In multi-step tool use, it's often easier to check whether the final outcome is right than to write down the best sequence of actions. Multi-step tasks don't favor RL by themselves, though. What matters is how hard good demonstrations are to produce compared with how easy outcomes are to check.</mark>

Imagine a user asks an agent to schedule a 30-minute meeting with Alice and Bob next week, at a time when everyone is free, and send an invitation, with three tools to do it: `get_calendar`, `find_available_slots` and `create_event`. <mark class="hl hl-takeaway" id="hl-fb0ed4" markdown="span">For SFT, you'd write out successful runs: check both calendars, find a common free slot, create the event. Real runs vary, though. A calendar can be unavailable, a tool can fail, the time can be taken, and the demonstrations have to cover those cases or the model has to generalize past them. For RL, the agent tries different sequences in a simulated environment, and each attempt is scored on how it ended. One that books a free slot earns 1, and so does one that hits an error, retries and then books correctly; one that books a time when Bob is busy, or sends duplicate invitations, earns 0. Nobody has to write the ideal sequence for every situation.</mark>

That example suggests three ways RL might help, none of which this post tests:

- <mark class="hl hl-takeaway" id="hl-cff913" markdown="span">**There may be many valid paths.** SFT learns the particular runs in its data. RL can reward any run that succeeds, including ones the demonstrations don't contain, such as checking each calendar separately or using a combined availability tool.</mark>
- <mark class="hl hl-takeaway" id="hl-e05b84" markdown="span">**The environment checks the outcome.** Running a tool shows whether an action worked, so if the reward can be computed automatically, RL learns from attempts without a reference run for each one.</mark>
- <mark class="hl hl-takeaway" id="hl-7b52fc" markdown="span">**Success depends on a sequence.** Each call can be well formed and the result still wrong. RL can score the final result of several actions, where SFT matches calls one at a time.</mark>

<mark class="hl hl-takeaway" id="hl-e8783d" markdown="span">There's a catch. When the reward only arrives at the end, it's harder to tell which actions earned it, RL may need many attempts, and a badly designed reward can teach shortcuts. And if good demonstrations covering the important cases are cheap to produce, SFT may still be the better choice. So these are potential advantages, not guarantees.</mark>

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
| `runs/2026-12-13-post10-k3-seed1/outputs/grpo-*.txt` | `scripts/lambda.sh run post10-k3-seed1` | A100, 1.70 h |
| `outputs/grpo-k3-compare.txt` | `uv run tinytools grpo-k3-compare` | Mac, from the saved replies |

**Before you rerun the A100 part.** The [tinytools README](https://github.com/bearbearyu1223/tinytools#post-10-rewarding-tool-calls-with-grpo) lists the rerun step by step ("Rerunning post 10 on Lambda, in order"); these are the parts you can't skip. Clone with Git LFS, as in [Setup](#setup): start A's adapters are LFS files, and a plain clone gets placeholder files the start refuses to load. The runner needs a Lambda account and its keys in `lambda.env`, as [`docs/lambda-playbook.md`](https://github.com/bearbearyu1223/tinytools/blob/main/docs/lambda-playbook.md) describes, and launches nothing until you approve its cost estimate. Two things in the repo belong to my runs and have to be set aside first: `runs/ledger.csv`, the spend record each experiment's cost cap is charged against, so a rerun under the same name is refused, and the links in `outputs/grpo/` that point `grpo-report` at my run folders. After each seed experiment, link its runs there instead. And the runner copies only committed files to the machine, so commit `outputs/grpo/stage2-design.txt`, which `grpo-report` writes, before launching stage 2.

**What was fixed, and when.** The training settings, the scoring rules, the thresholds and the rule that picked stage 2's change were fixed at tinytools commit [`2340019`](https://github.com/bearbearyu1223/tinytools/commit/2340019), before any seed ran. Seed 1 ran from `12b61cd`, which adds only a line to the run record, seed 2 from `64ef1d7` and seed 3 from `55b2cbb`, the commits that add the previous seed's results. Between `2340019` and `55b2cbb`, the other commits add post 9's review tools and the figure code; none changes the training, the scoring or the experiment files. Seed 1's first launch was refused for lack of capacity, so its run folder is `2026-11-25-post10-seed1-2`, the second try.

**The experiment files.** Milestone 1 is the commands in [`tinytools/experiments/milestone1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/milestone1.toml), run at tinytools commit `74d9050`. Its capture is in [`tinytools/runs/2026-11-25-milestone1/outputs`](https://github.com/bearbearyu1223/tinytools/tree/main/runs/2026-11-25-milestone1/outputs), where one fixed note line was reworded by hand after the run, and no measurement changed. Each seed experiment is the commands in its own file, [`post10-seed1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed1.toml) (and [`seed2`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed2.toml), [`seed3`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed3.toml)): score the start on the held-out sets and its train-sample groups, train RL, train SFT on the same prompts, score both, train the shuffle control and score it, and last, recompute the RL run's KL to the start in 32-bit floats for [§7](#one-change)'s rule. No command passes a training setting, so every run uses `grpo.MAIN`, the settings in [§1](#the-loop-on-tool-calls)'s table, at the commit the experiment runs from. Stage 2's runs are [`post10-stage2-seed1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-stage2-seed1.toml) (and [`seed2`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-stage2-seed2.toml), [`seed3`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-stage2-seed3.toml)): train RL with the one change, which each run reads from `outputs/grpo/stage2-design.txt`, the file [§7](#one-change)'s rule wrote, and score it on the held-out sets. Seed 1 ran from `553599d`, the commit that adds the main result and that file, seed 2 from `8f78546` and seed 3 from `64ab6b9`, the commits that add the previous stage 2 seed's results. The K = 3 follow-up ([§7](#three-inner-steps)) is [`post10-k3-seed1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-k3-seed1.toml): train RL seed 1 with three inner steps and nothing else changed, score it, and recompute its KL. It ran from `58a1b60`; a first attempt from `04150f1` stopped when copying the code to the machine timed out, before any training.

**The model and the hardware.** The model is [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) at revision `8faed761d45a`, read with Qwen2.5-1.5B-Instruct's tokenizer at `989aa7980e4c`, and each start's adapter is checked against post 9's `checkpoints.json` before it's used ([§4](#the-arms)). Each run that trained or scored used one A100 40 GB from Lambda at \\$1.99 an hour, the price their API gave at launch (the kill test, which trained nothing, ran on an A10 at \\$1.29), and everything cost \\$30.64 over 15.66 hours ([§5](#time-and-cost)). Every capture's header names the GPU and the PyTorch build, and each run's `run.json` lists the other library versions.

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

Every command that trains, scores or reports also has a `--quick` mode that runs the whole pipeline end to end on a Mac with Qwen2.5-0.5B stand-ins in place of the 1.5B starts. Its numbers check that the code runs; none of them is a result, and none appears in this post.

---

### What's next {#whats-next}

This experiment showed that RL can teach a small model better decisions about calling a tool from an outcome reward alone. But with the right answers available, SFT on the same prompts learned the same behavior faster and did better on our tasks, and on BFCL the two couldn't be told apart. In this setting I haven't found a clear advantage for learning from rewards over learning from demonstrations. That leaves the question I'm most interested in: does RL become more useful when the right answer is no longer a single call but a sequence of decisions?

So far every task has been one decision: call the offered tool, or decline. To rename a document, the model may first need to search for it, pick the right one, then call `rename_document`. Post 11 lets one call feed the next, and that's where the near misses this post left out belong, the ones where the offered tool does a step of the job. It's also where the model can ask the user when a request could mean more than one person or file, since a conversation with several turns lets the user reply and the reward can score the whole exchange. I want to see whether RL can learn from how a whole interaction ends, and whether that gives it an edge over SFT when good sequences are harder to write down.

I expect [the GRPO loop](#the-grpo-loop) to change little and the sampling a lot. Each of a task's eight samples becomes an **episode**, the whole interaction in order. One might go:

1. Call `search_documents` to find the document.
2. Receive the search results.
3. Call `rename_document` on the one it found.
4. Receive the tool's confirmation.
5. Reply to the user.

Each episode runs in its own fresh copy of the made-up world, as the checker's calls already do, the reward scores how it ended, and the advantages compare the eight. The update trains only on the tokens the model wrote, in the context it saw at each turn, and doesn't run the tools again: it reuses the results recorded during sampling, so the model learns from what actually happened. An episode with five tool calls is still one sample in its group, not five GRPO steps.

RL worked for single-step tool decisions, but SFT was the simpler and faster solution when the right answers were available. What happens when the model has to discover a successful sequence of actions, rather than learn from one already written down? That's where post 11 begins.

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
| probability ratio | a token's probability under the model being trained over its probability under the model that sampled the reply | 1 in the main runs, §5; moves away from 1 at the K = 3 follow-up's later inner steps, §7 |
| clip | PPO's cap: no further push on a token once its ratio has moved more than 0.2 from 1 in the pushed direction | never acts in the main runs; acts in the K = 3 follow-up |
| inner steps | gradient steps on one batch of sampled replies before sampling again | 1; 3 in the K = 3 follow-up |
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
| half-width | half an interval's length | `hw` in [`grpo-report.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/outputs/grpo-report.txt) |
| bfloat16 (bf16) | a 16-bit number format, the one training runs in; it keeps far fewer digits than 32-bit floats | §5 |
| equivalence margin $$M$$, guard $$X$$ | "matches" if the interval lies within ±$$M$$; declining on $$R$$ may fall by at most $$X$$ | 5 and 5 |

---

### References

- Qian et al., [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958) (NeurIPS 2025; arXiv v1) — cold-start against SFT-initialized GRPO, cited in the introduction. §4.3: "this setup still underperforms compared to cold start GRPO. We hypothesize that SFT initialization leads to memorization and overfitting", and "PPO benefits from SFT initialization ... whereas GRPO performs better when trained from scratch". Table 1, irrelevance, Qwen2.5-1.5B: 56.44 from a cold start, 58.63 for GRPO after SFT on 400 rows (the reversal). Appendix B: the 400 SFT rows "differ in content" from the RL data and include "a <think> field ... distilled from Deepseek-R1"; Table 8: 4 rollouts, "KL Loss Used False". The memorization cause is their hypothesis.
- Zhang et al., [Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning](https://arxiv.org/abs/2505.00024) (ICLR 2026; arXiv v2) — cited in the introduction and §4. §4.3, Equation 5: the reward is 1 only if the reply "contains both <think>...</think> and <tool_call>...</tool_call> tags" and the call "exactly matches the ground-truth call ... in both tool name and all argument key-value pairs", with no path for declining. §5.3.1: "performance improvements from post-training are limited for smaller models (0.5B and 1.5B)". §5.3.2, Table 3: "we do not observe improved performance under equal data budgets ... (83.17% vs. 83.24%)" for SFT followed by RL against RL alone (model size not stated there). Table 4 and Finding 3: without the reasoning format, 76.24 against 80.38 on BFCL's live items; "Binary rewards lead to superior performance compared to fine-grained rewards".
- Chu et al., [SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training](https://arxiv.org/abs/2501.17161) (ICML 2025; arXiv v2) — cited in the introduction. Llama-3.2-Vision-11B trained with PPO on card arithmetic (GeneralPoints) and navigation (V-IRL), both RL and SFT from an SFT start. §6: "RL is unable to recover out-of-distribution performance when starting from such a checkpoint", about an overly tuned SFT checkpoint; §5.4: "SFT is necessary for RL training when the backbone model does not follow instructions".
- Patil et al., [The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models](https://proceedings.mlr.press/v267/patil25a.html) (ICML 2025, PMLR 267) — cited in §2. App. C.2: "Irrelevance (I): Single or multiple available tools, but no function invocation is expected". App. B: irrelevance items built by Function Parameter Removal, "This will be used in the irrelevance category". The one-function count is from `bfcl-eval` 2025.12.17's data files, printed in §2, not from the paper.
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (ICML 2026; quotes from arXiv v2) — cited in §4 as a relative of the shuffle control. Their random reward is drawn independently per answer ("randomly assigned independently of the model rollouts", Appendix B), with no KL term; with a single gradient update per rollout, random rewards "fail to yield consistent performance" (§4).
- Yuan et al., [Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825) (arXiv v2) — rejection-sampling fine-tuning, cited in §4 to say why SFT on the same prompts isn't it. §3.3: the SFT model samples 100 reasoning paths per question at temperature 0.7, the distinct correct ones are added to the original data, and the result is fine-tuned "on pre-trained LLM".
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (2024) — GRPO (§4.1), the objective post 8 implemented and this post reuses, with $$\beta = 0.04$$ and "a single update following each exploration stage" (§4.2).
- Yu et al., [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) (NeurIPS 2025) — "A zero advantage results in zero policy gradients" (§3.2, said of GRPO's advantage term; DAPO's own loss drops the KL term, §2.3); with the KL term on, an all-equal group gets no push from the reward only (this post's §1).
- Liu et al., [ToolACE: Winning the Points of LLM Function Calling](https://arxiv.org/abs/2409.00920) (ICLR 2025) — the SFT data behind the start, from post 9.
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) (2024; arXiv v2) — the model family, cited in §6. §1 lists "easier tool use" among the improvements; §2 adds "two new tokens for tool functionality"; the post-training sections (§4) describe no tool-use data.
- Qwen Team, [Function Calling](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html) (Qwen documentation, v2.5) — cited in §6: "Qwen2.5 were pre-trained with various types of templates that could support function calling".

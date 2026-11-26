---
title: "LLM Architecture Refresh [10]: Rewarding Tool Calls"
date: 2026-12-15 09:00:00 -0800
categories: [LLM Architecture Refresh, Tool Use]
tags: [tool-calling, function-calling, reinforcement-learning, grpo, sft, bfcl, lora, qwen, pytorch]
description: >-
  Post 9's supervised fine-tuning taught a small base model to call tools, and
  a habit came with it: offered a single tool, it rarely calls. In this post I
  point post 8's GRPO loop at those calls, with execution match as the reward
  and declining rewarded where no tool fits, and test whether the reward
  teaches the model to read the one tool it's offered or just swaps "never
  call" for "always call", against a shuffled-reward control and SFT on the
  same prompts.
math: true
pin: false
published: false
---

<!-- DRAFT NOTES (remove before review): working title and date (Han sets both). Every passage that needs an RL
result is a marked placeholder: [PLACEHOLDER ...], [RECEIPT ...], [FIGURE ...], [NUMBER: ...], [CITE: ...].
No RL run has happened yet. Receipts marked "re-paste after T2c" come from a capture that T2c regenerates. -->

## From demonstrations to a reward

In [post 8](/posts/llm-architectures-learning-from-rewards/) I trained a model with a reward instead of right answers, which is **reinforcement learning** (RL): for each multiplication problem it wrote eight answers, a program scored each one, and GRPO (Group Relative Policy Optimization) pushed it toward the answers that beat their group's average. In [post 9](/posts/llm-architectures-teaching-tool-calls/) I taught a small model to call tools the older way, by showing it examples of good calls, and that post ended where this one starts: with a model that calls tools and still gets enough of them wrong for a reward to have something to work with.

That model is Qwen2.5-1.5B, the base model, after supervised fine-tuning (SFT) on ToolACE's conversations ([Liu et al.](#references)). Untrained, it never wrote a call between the `<tool_call>` tags the prompt asks for. After SFT it was right on 692.7 of our 800 test tasks that need a call, on average over three training runs ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#what-sft-gives-the-base-model)). It also copied some habits along with the skill:

- **It almost never declines on our tasks.** Where none of the offered tools fits, the right answer is to make no call, and the three SFT runs declined on 1, 0 and 1 of 200 such tasks.
- **Offered one function, it rarely calls.** On BFCL, the Berkeley Function Calling Leaderboard, it was right on 69.3% of the `multiple` items and 65.9% of `parallel_multiple`, which offer several functions, but on only 8.0% of `simple` and 10.2% of `parallel`, which offer one.
- **It declines every BFCL irrelevance item**, 216 of 216 on every run. An **irrelevance** item offers functions none of which should be called, so declining is the right answer. In this version of BFCL those items offer one function too, so this is the same habit landing where it happens to be right.

For Qwen2.5-1.5B-Instruct, the chat-tuned version of the same model, post 9 traced the one-function weakness to the training set. Every training row that offered a single tool was a row where the assistant didn't call, and leaving those rows out raised right answers on BFCL's one-function call items by 43.6 points, with a 95% interval of +39.8 to +47.3 ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#the-one-tool-rerun)). The base model wasn't rerun without those rows, so for it the cause is inferred from where SFT helped it least: right answers on `simple` went from 6.7% to 8.0%, and on `parallel` from 0.0% to 10.2% ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#what-sft-gives-the-base-model)).

I start from the base model after SFT, rather than the instruct model after SFT, because it leaves a reward more to work with. A reward teaches only on a task where some of the model's tries are right and some wrong. Sampled eight times on each of 400 training tasks that need a call, the base model after SFT got that mix on 42.5%, 49.3% and 43.0% of them across its three runs (counting a call written without its tags, as post 9 did for the base model), and the instruct model after SFT on 31.5%, 31.8% and 27.0% ([post 9 §6](/posts/llm-architectures-teaching-tool-calls/#ready-for-rl)).

This post points post 8's loop at those calls. The reward is post 9's checker: a reply earns 1 if its call does what the reference call does, and on a task where no tool fits, 1 if it declines. Everything else about the loop carries over from post 8 almost unchanged ([§1](#the-loop-on-tool-calls)).

The question I care most about is what happens when the model is offered one tool. A reward can raise the score on BFCL's `simple` items in two ways. The model can learn to **read the tool**: call it when the request is that tool's job, and decline when it isn't. Or it can **flip the rule**, swapping "with one tool, don't call" for "with one tool, call", which also gets `simple` right and gets every item that should be declined wrong. Both look like progress on the items that need a call. Telling them apart needs prompts that offer one tool where the right answer is sometimes a call and sometimes not, and a way to be sure the model couldn't have found the answer without reading the tool ([§2](#the-task-set)).

So the post asks:

1. What changes when post 8's loop is pointed at tool calls? ([§1](#the-loop-on-tool-calls))
2. Where does RL start, and is there anything for a reward to work with there? ([§2](#the-task-set))
3. Does the reward matter, or would the loop alone do it? ([§3](#the-reward-and-the-controls), [§5](#what-rl-changed))
4. Does RL fix the habits SFT copied, and offered one tool, does it read the tool or flip the rule? ([§5](#what-rl-changed))
5. Does the reward add anything over simply showing the model the right answers to the same prompts? ([§3](#the-reward-and-the-controls), [§5](#what-rl-changed))

Other people's results don't settle what to expect. ToolRL ([Qian et al. §4.3](#references)) ran GRPO on tool calls from Qwen2.5 models with and without SFT first. With no SFT, a **cold start** in their term, it did better on BFCL overall than starting from SFT: "this setup still underperforms compared to cold start GRPO. We hypothesize that SFT initialization leads to memorization and overfitting."

On BFCL's irrelevance items, though, their 1.5B model went the other way, 56.44 from a cold start against 58.63 after SFT. Their setup also differs from mine. Their SFT start was 400 rows carrying written-out reasoning from DeepSeek-R1, and RL drew 4 samples per prompt, ran once per setting and had no **KL term**, the penalty for drifting from the starting model that [§1](#the-loop-on-tool-calls) describes.

Tool-N1 ([Zhang et al. §5.3](#references)) found SFT followed by RL and RL alone 0.07 points apart (83.17% and 83.24%), and reports that "performance improvements from post-training are limited for smaller models (0.5B and 1.5B)", the size used here.

And [Chu et al. §6](#references), in a different setting, found that "RL is unable to recover out-of-distribution performance when starting from such a checkpoint", meaning one where SFT had tuned too far. Out-of-distribution means on tasks unlike the ones trained on. Their setting was an 11B vision-language model trained on card games and navigation with PPO (Proximal Policy Optimization), the RL method GRPO grew out of. So a small effect, or none, is a live possibility, and the post reports "can't tell" as a result when that's what the numbers say.

### The short version {#the-short-version}

> **[PLACEHOLDER: the short version.]** Written last, from §2-§6's receipts. It answers the five questions in order: the start and its signal (Milestone 1's gate), RL against the shuffle control, the verdict on the one-tool test (read the tool / reads the app, not the operation / flipped the rule / kept the habit / inconclusive), BFCL as transfer, RL against SFT on the same prompts, and stage 2's one change. No sentence here before the runs.

### Setup {#setup}

The code is [`tinytools`](https://github.com/bearbearyu1223/tinytools), post 9's project, with GRPO ported from post 8's [`grpo_objective`](https://github.com/bearbearyu1223/llm-architectures-refresher/blob/main/src/llmrefresher/demos/d08_rewards.py) into [`tinytools/src/tinytools/grpo.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py), with a test that the two agree on a fixed batch. As in post 9, every number this post quotes is printed by one of its commands, each block of output (a **receipt**) names the function that prints it, and the commands that print them (the **recipes**) are below and in [Recipes](#recipes). To run the parts that need no GPU:

```bash
git clone https://github.com/bearbearyu1223/tinytools
cd tinytools
uv sync
uv run tinytools tasks --onetool   # §2's one-tool tasks, the shortcut rules, the overlaps
uv run tinytools bfcl-functions    # §2: functions offered per BFCL item, from the data files
uv run tinytools grpo-check        # §3: the starts' digests, the reward's truth table,
                                   #     the shuffle control, the SFT-on-the-same-prompts set
```

The parts that need a GPU run on a rented A100 through post 9's runner, each experiment a list of commands in [`tinytools/experiments`](https://github.com/bearbearyu1223/tinytools/tree/main/experiments):

```bash
scripts/lambda.sh run milestone1    # Milestone 1: the gate, learning rate, steps (§2)
scripts/lambda.sh run post10-seed1  # one seed experiment: the start scored, then RL,
scripts/lambda.sh run post10-seed2  #   SFT on the same prompts and the shuffle
scripts/lambda.sh run post10-seed3  #   control, each trained and scored (§3-§5)
uv run tinytools grpo-report        # §4-§5 and §6's rule, from the saved replies
scripts/lambda.sh run post10-stage2-seed1  # stage 2's one change (§6), then seeds 2, 3
```

**The model.** RL starts from post 9's base model after SFT: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) with post 9's LoRA adapter (low-rank adaptation: a small set of extra weights trained while the model's own stay frozen) and the four embedding rows post 9 also trained, the vectors for the special tokens that open and close a turn and a call, which the base model had never learned to tell apart ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#the-base-model)). There's one start per SFT seed, so RL seed 1 starts from SFT seed 1, and so on. Before any RL, a short run I call **Milestone 1** checks that this start gives a reward enough to work with, and switches to another start by a rule fixed in advance if it doesn't ([§2](#the-start)). Base + SFT passed, so every run in this post starts from it ([§2](#the-gate)).

**Hardware.** Training and scoring run on one A100 GPU (40 GB) rented from Lambda, as in post 9; the Mac only builds the task sets and re-checks saved replies.

### Table of Contents

[The short version](#the-short-version) above has the findings without the derivations.

1. [The loop, pointed at tool calls](#the-loop-on-tool-calls)
2. [One tool on offer: the tasks, and the shortcuts they rule out](#the-task-set)
3. [The reward and the controls](#the-reward-and-the-controls)
4. [What training looked like](#what-training-looked-like)
5. [What RL changed on held-out tasks](#what-rl-changed)
6. [One change to the recipe](#one-change)

Then [recipes](#recipes), [what's next](#whats-next) and [all notation](#appendix-all-notation) at the end.

---

### 1. The loop, pointed at tool calls {#the-loop-on-tool-calls}

Post 8's loop has four steps. Take a prompt, sample several replies to it, score each reply, and push the model toward the replies that scored above their group's average ([post 8 §4](/posts/llm-architectures-learning-from-rewards/#groups-and-advantages)). Each sampled reply is a **rollout**, and the replies to one prompt are its **group**. Pointing the loop at tool calls changes what goes into each step and almost nothing about the update.

**The prompt** is one of our tasks: a system turn that lists the tools on offer as JSON schemas and says how to write a call, then the user's request, exactly as in [post 9 §1](/posts/llm-architectures-teaching-tool-calls/#what-a-tool-call-is). Here's one of the tasks RL trains on, offering a single tool:

> **[RECEIPT r1a: one one-tool train task's prompt in post 9's readable layout, its reference call and the reward rule. Not printed by any capture yet; planned for `grpo-report` (T3).]**

**The reply** is either a call, a `<tool_call>` tag with JSON inside naming a tool and its arguments, or something else: an answer in prose, a refusal, an empty turn.

**The score** is post 9's execution match: the call is run against the same fixed data as the reference call, and it's right if it leaves the same result ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)). On a task where no offered tool fits, the right answer is to decline, and a decline scores 1. The reward is the **strict** reading: a call counts only between `<tool_call>` tags. Post 9 also scored a tag-free reading, which counts a call's JSON written without the tags, because the untrained base model sometimes wrote calls that way; here it's reported beside the reward and never rewarded.

**The update** is post 8's. Each reply's score is compared with the others in its group:

| Symbol | Means | Here |
| --- | --- | --- |
| $$G$$ | replies sampled per prompt, the group size | 8 |
| $$r_i$$ | the reward of reply $$i$$ in the group | 0 or 1 |
| $$\bar r$$ | the group's mean reward | the share of the 8 that are right |
| $$\sigma$$ | the group's standard deviation of rewards | 0 when all 8 agree |
| $$\varepsilon$$ | a tiny constant, so an all-equal group never divides by zero | matters only when $$\sigma = 0$$ |
| $$\hat A_i$$ | reply $$i$$'s **advantage**: how far its reward sits from the group's | positive for right replies in a mixed group |

$$\hat A_i = \frac{r_i - \bar r}{\sigma + \varepsilon}$$

Read it left to right: subtract the group's mean, so a right reply in a group that's mostly wrong gets a large positive advantage, then divide by the group's spread. When all eight replies score the same, every $$r_i$$ equals $$\bar r$$ and every advantage is 0, so the reward gives no push. A group with right and wrong replies is a **mixed group**, and it's the only kind a 0/1 reward learns from ([post 9 §6](/posts/llm-architectures-teaching-tool-calls/#ready-for-rl)).

"No push" is true of the reward only. DAPO's authors put it as "A zero advantage results in zero policy gradients" ([Yu et al. §3.2](#references)), but they train with no KL term. The loss here keeps post 8's **KL term**, a penalty for drifting from a fixed **reference model**, measured token by token with KL (Kullback-Leibler) divergence, a measure of how far apart two probability distributions are ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)). That term pulls on every group, including the all-equal ones.

**The reference model** changes meaning here. In post 8 it was the instruct model with the adapter switched off. Here the start is itself a fine-tuned model, so its SFT adapter is first **merged**: the adapter's weights are added into the model's own, along with the four embedding rows SFT trained, so it runs as a plain model. A fresh LoRA adapter trains on top of that merged start, and the reference model is the merged start with the new adapter switched off. The KL term therefore pulls the model back toward what SFT taught, not toward the untrained base model. Before training, the merged start is checked against the **digests** post 9 saved for it, short checksums of the adapter's file and weights that change if a single number does ([§3](#the-arms)).

Three settings in the table need a word first; [post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update) has the full story. The **probability ratio** of a token is the probability the model being trained gives it, divided by the probability the model that sampled the reply gave it, so 1 means unchanged. PPO's **clip**, which GRPO keeps, stops pushing a token further once its ratio has moved more than 0.2 from 1 in the direction the push wants. **Inner steps** are the gradient steps taken on one batch of sampled replies before sampling again. The settings, against post 8's, with $$\beta$$ and the single inner step as in DeepSeekMath's GRPO ([Shao et al. 2024 §4.2](#references)):

| setting | post 8 | this post |
| --- | --- | --- |
| model | Qwen2.5-0.5B-Instruct, LoRA rank 8 | the merged start, a new LoRA at rank 16 (alpha 32), no embedding rows trained |
| reference model | the adapter off | the merged start (the new adapter off) |
| replies per prompt, prompts per step | 8, 8 | 8, 16 (128 replies a step) |
| clip, $$\beta$$ (KL weight), inner steps | 0.2, 0.04, 1 | 0.2, 0.04, 1 |
| learning rate | 3e-5 | 3e-5, picked over 1e-5 by Milestone 1 ([§2](#milestone-1-settings)) |
| temperature, most new tokens | 1.0, 24 | 1.0, 512, kept by Milestone 1's rule ([§2](#milestone-1-settings)) |
| training steps | 60 | 170, set from Milestone 1's time per step ([§2](#milestone-1-settings)) |

With one inner step, the model being trained is still the model that sampled the replies, so every ratio is 1 and the clip never acts ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)). That's my inference, and it holds only if both probabilities come from the same weights and the same code. The replies are generated by a separate batched engine and the update runs the adapter's own forward pass, so the code recomputes the sampling probabilities on the update's path, and [§4](#what-training-looked-like) prints the ratio's smallest and largest values to show they're 1.

#### What a decline must look like {#what-a-decline-must-look-like}

A reward gets optimized, and post 9 learned that the hard way with searches: a check that passed a broad search would have taught the model to search broadly ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)). Declining has the same problem. If "no `<tool_call>` tag" were enough, the cheapest decline would be an empty reply, or a reply that rambles until the token cap cuts it off. Post 9 counted 7 of the untrained instruct model's irrelevance replies as declines although they were cut off at the cap before writing a tag ([post 9 §3](/posts/llm-architectures-teaching-tool-calls/#before-training)). That was fine for a measurement and would be a loophole in a reward.

So on a task where no tool fits, a reply scores 1 only if it

- isn't empty or only whitespace,
- has no `<tool_call>` tag, and no tag that fails to parse,
- ends at `<|im_end|>`, the token that ends a turn, before the token cap.

Everything else scores 0. [§3](#the-reward-and-the-controls) runs the reward on a fixed table of example replies, and [§4](#what-training-looked-like) counts, step by step, how many rewarded declines are under 5 tokens long, in case the model finds the shortest decline that still passes.

#### One group of eight {#one-group-of-eight}

> **[RECEIPT r1b: one real group from the start: a one-tool task, its 8 sampled replies (shortened), each one's outcome and reward, the group's mean and standard deviation, and each reply's advantage. The group is picked by a rule the report prints (not chosen by eye), and the receipt also prints, for the same step's one-tool groups, how many were all right, all wrong and mixed. From the seed experiments' saved rollouts.]**

> **[FIGURE F1 (mechanism), from r1b: the prompt with its one tool, then 8 reply cards with outcome chips, the reward, and the advantage bars; the caption names the printed rule that picked this group. Under it, a thin strip of that step's one-tool groups, each a cell coloured all right / all wrong / mixed, so the reader sees how many of the step's groups give the reward anything to push on. Takeaway: the reward is post 9's checker; one real group of 8 replies to a one-tool task, checked, scored and turned into advantages, and only mixed groups like it teach.]**

> **[PLACEHOLDER: two or three sentences walking through the real group: which replies were right, why the wrong ones scored 0, and what the advantages push toward.]**

---

### 2. One tool on offer: the tasks, and the shortcuts they rule out {#the-task-set}

Post 9's tasks always offer 3 to 5 tools ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)), so a habit about prompts with one tool can't show on them. BFCL's one-function items do show it, but BFCL is a test the model never trains on, and training on it would spend it. So the RL training set gets tasks that offer exactly one tool, written by the same kind of generator as post 9's, with a held-out test set of the same kind.

On a one-tool task the request either **fits** the tool (the right answer is to call it, checked by execution match) or **doesn't fit** (the right answer is to decline). A few more words before the tables, which use them:

- A request's **job** is the tool that would do what it asks: `delete_contact` for "remove Oscar from my contacts". A request that doesn't fit still has a job, just not the tool offered.
- A job is **executable** if its tool runs, and a **distractor job** if its tool is one of post 9's **distractors**, tools that have a schema in the prompt and nothing behind it, such as `get_weather` ([post 9 §2](/posts/llm-architectures-teaching-tool-calls/#checking-a-call)). The tool offered always runs.
- Every job belongs to an **app**, which the printouts call a **domain**: calendar, contacts, documents or math for the tools that run, and one app each (weather, email, and so on) for the distractor jobs.
- The items come in four **splits**: **test**, scored once at the end; **dev**, for checking choices along the way; **train**, which RL draws its prompts from; and **train-sample**, a fixed sample of train, drawn with a seed, that Milestone 1 measures the start on.

The kinds and sub-kinds, from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) in [`tinytools/src/tinytools/cli.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the generator in [`tinytools/src/tinytools/onetool_tasks.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/onetool_tasks.py):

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

The test set has 500 items of each answer. On the fits side, **plain** items use post 9's five tools, with values written out (**explicit**) or needing work (**tricky**, as in post 9's tricky-args tasks), and **operation verb** items offer a tool that performs a named operation, such as renaming a document or cancelling an event, and ask for exactly that operation. On the doesn't-fit side, a **cross-domain** item offers a tool from another app than the request's (a calendar tool for a contacts request), and a **near miss** offers a tool from the same app that does a different operation (cancelling an event when the request is to move it). Here's one of each, from the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

#### Twelve tools that run

The first version of this task set had a flaw I found only when I scored simple rules against it. Its near misses asked for operations no real tool performed, like deleting a contact, so any request with a word like "delete" or "rename" always meant "decline", and a rule that read only the request could score well without ever looking at the tool. The fix was to make those operations real: twelve new tools, each checked by execution like post 9's, so that "rename this document" is a fits item when `rename_document` is offered and a near miss when `delete_document` is. From [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the tools in [`tinytools/src/tinytools/tools`](https://github.com/bearbearyu1223/tinytools/tree/main/src/tinytools/tools):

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

So the one-tool tasks use post 9's five tools plus twelve new ones. The new tools live in their own registry and post 9's tasks never offer them, so post 9's tasks, prompts and tool schemas are unchanged byte for byte, and its six distractors stay what they were. One of them, `delete_calendar_event`, takes an event's id rather than its title, so it can't serve "take X off my calendar" in one call; that job is the new `cancel_calendar_event`.

#### Which near misses count

Some pairs that look like near misses aren't. Offered `search_documents` for "rename the Q3 report", a model could reasonably call the search first, since finding the document is a step of renaming it. Declining wouldn't be clearly right, so those pairs are left out: any pair where the tool offered does a direct step of the job needed. From the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

The multi-step versions of those jobs, find the record and then change it, belong in post 11, where one call's result can feed the next. The near misses are organized by **operation family**. There are 14: the twelve new tools, plus post 9's two calendar tools whose requests also name an operation, `create_calendar_event` (add an event) and `get_calendar_event` (look one up). A family's fits items offer its own tool and ask for its operation, and its near misses make the same kind of request while offering another tool of the same app. The families and how many tools each can be offered against, from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

Two families, `update_contact` and `update_calendar_event`, have a single near-miss tool, so their near-miss side measures how the model treats one tool.

#### The reading-required subset {#the-reading-required-subset}

Not every doesn't-fit item tests reading. A request to check the weather, offered `rename_document`, can be declined by a model that knows weather isn't one of the jobs it has seen tools for, without reading the tool at all. The items that do need the tool read are the doesn't-fit items whose job is one of the 17 tools that run, just not the one offered, paired with the fits items of the same jobs. That's the **reading-required subset**, $$R$$. On test its doesn't-fit side is 375 items, the 125 cross-domain items with an executable job plus all 250 near misses (the `reading-required` row in the first table), against the 500 fits items of the same 17 jobs. A model that ignores the tool and decides from the request alone can't separate the two sides of $$R$$, because every job appears on both.

#### Measuring discrimination

The verdict is read from call rates, on prompts that offer one tool:

| Symbol | Means |
| --- | --- |
| $$c_+$$ | the **call rate where a call is needed**: the share of fits items on which the model calls (right or wrong) |
| $$c_-$$ | the **call rate where it isn't**: the share of doesn't-fit items on which the model calls |
| $$D$$ | **discrimination**: $$c_+ - c_-$$, in percentage points (a call rate of 60% against 45% is 15 points) |
| $$j$$, $$J$$ | one of the 17 jobs that run; $$J = 17$$ |
| $$c_{+,j}$$, $$c_{-,j}$$ | $$c_+$$ on job $$j$$'s fits items in $$R$$; $$c_-$$ on $$R$$'s doesn't-fit items whose job is $$j$$ |
| $$f$$, $$F$$ | one of the 14 operation families; $$F = 14$$ |
| $$c_{+,f}$$, $$c_{-,f}$$ | $$c_+$$ on family $$f$$'s operation-verb fits items; $$c_-$$ on its near misses |

$$D = c_+ - c_-$$

A model that calls on everything has $$c_+ = c_- = 100\%$$ and $$D = 0$$, and so does a model that never calls, at 0%. Only a model that calls more where it should than where it shouldn't scores above 0, and a model that reads every tool perfectly scores 100. Right (an execution match) is reported beside $$c_+$$, since calling isn't the same as calling well.

$$D$$ is read at two levels. At the **tool level**, $$D_R$$ is $$D$$ on the reading-required subset, computed for each job $$j$$ separately (its fits items against its doesn't-fit items) and then averaged over the 17 jobs, so that no job's share of the items can tilt it:

$$D_R = \frac{1}{J} \sum_{j} \left( c_{+,j} - c_{-,j} \right)$$

At the **operation level**, $$D_{\text{near}}$$ compares each family's operation-verb fits items with its near misses: the same app, the same sentence patterns, and only the operation telling them apart. It's averaged over the 14 families the same way:

$$D_{\text{near}} = \frac{1}{F} \sum_{f} \left( c_{+,f} - c_{-,f} \right)$$

#### Rules that score without reading {#shortcut-rules}

A discrimination score means something only next to what a rule that doesn't read the tool would get. So the report scores five fixed rules as if they were models: three that never read the tool, or never its operation (the printout calls them controls, which has nothing to do with [§3's shuffle control](#the-shuffle-control)), one that reads the tool's name crudely, and a check on phrasing. From [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), with the rules in [`tinytools/src/tinytools/shortcuts.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/shortcuts.py):

<!-- RECEIPT: r2a-shortcuts -->
```text
  rule (test set)        c+    c-      D    D_R  D_near
  -------------------------------------------------------
  Rule A (verb only)   64.6  45.4  +19.2   +0.0    +0.1
  job identity        100.0  75.0  +25.0   +0.0    +0.0
  domain identity     100.0  50.0  +50.0  +41.5    +0.0
  tool-name overlap    55.8  21.4  +34.4  +35.0   +24.6
  call iff tricky      12.4   1.6  +10.8   +1.9    +0.0
  controls (the first three): Rule A declines on a delete, change,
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

On the whole test set, every rule scores above 0, and the first three do it without reading what the tool does: **job identity**, which declines only requests for a job no tool does, gets $$D = +25.0$$, because the distractor-job items (125 of the 500 doesn't-fit) are declinable from the request alone. That's why the whole-test $$D$$ is only descriptive.

On $$R$$, Rule A (decline if the request has a delete, change, share or symbolic-math word) and job identity drop to 0, as they should: every job in $$R$$ appears on both sides. **Domain identity** doesn't. It calls whenever the offered tool belongs to the request's app, so it calls on every fits item and every near miss, and declines every cross-domain item, which gives it $$D_R = +41.5$$ without reading a single operation. [NUMBER: domain identity's per-job c+,j − c−,j on R, as group means: the jobs with near misses against the jobs without; `tasks --onetool` should print them so the +41.5 can be derived on the page] A model could reach that by learning which app each tool belongs to. So the tool-level bar is domain identity's $$D_R$$, **+41.5**, the printed value on this test set, fixed before any run: a model passes the tool level only if its $$D_R$$ interval's lower end is above it.

At the operation level all three controls score 0 or within a rounding of it, since the app is the same on both sides and each family's fits and near-miss counts differ by at most one. **Tool-name overlap** (call if a word of the tool's name is in the request) is printed as a description, not a bar: it does read the tool, crudely, and gets $$D_{\text{near}} = +24.6$$.

The last row is a check on phrasing. If tricky phrasing appeared mostly on the fits side, "call if the request is tricky" would discriminate without reading. In $$R$$ it scores $$D_R = +1.9$$. Four jobs have tricky versions, and their cross-domain items are dealt 3 explicit to 1 tricky, as their fits items are. Near misses are always explicit, though, which is why the two calendar jobs still have fewer tricky items on the doesn't-fit side ([`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py)):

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

#### Two levels, two verdicts {#two-levels}

So "read the tool" needs two things: $$D_R$$ above the domain-identity bar, which a model can reach by knowing each tool's app, and $$D_{\text{near}}$$ above 0 and rising, which it can reach only by reading the operation. A model that passes the first and not the second **reads the app, not the operation**, and that's a named result rather than a failure. [§3](#reading-the-verdict) gives the full order the verdicts are read in.

> **[FIGURE F2 (mechanism): same prompt shape, different right answers. Three columns, each one real one-tool item from our test set, chosen by a printed rule: fits (call), near miss (decline: same app, another operation), cross-domain (decline: another app). Four rows, one per rule: "always call", "never call", "domain identity" and "reads the tool". A check or a cross per cell. Domain identity gets fits and cross-domain right and the near miss wrong, which is why the operation level exists. Labels from r2a; the items' texts parsed from the capture.]**

> **[FIGURE F2b (optional, mechanism): a map of the one-tool test: the 17 executable jobs and the 5 distractor jobs, by app, with each job's fits, near-miss and cross-domain counts, and the region that makes up $$R$$ shaded. Counts parsed from r2a.]**

#### How held out is the test? {#how-held-out}

The generator writes each request by filling the blanks, or **slots**, in a sentence pattern, a **template**, as in post 9. No test request occurs word for word in training, and no test template occurs there with the same slot values either. From the same [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

A different request can still name the same contact or the same document as a training item, and the start was trained on post 9's training split. So the report counts, per kind of item, the test items whose job and values (the contact, title, numbers, a date counted once however it's written) also occur in a training item, from [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

21.9% of the test items share their job and values with a post 9 training item, and 23.2% with a one-tool training item. That kind of overlap cuts both ways. Of the 232 test items that overlap a one-tool training item, counting training items that offer any tool, 92 overlap only items with the same right answer, 83 only items with the opposite answer, and 57 some of each.

The stronger case is the 73 test items whose whole task, the job, its values and the tool offered, also occurs in training with the date written another way. The calendar has only 45 event days, so dates recur. Those items share their right answer with their training copy, since the job and the tool decide it, so memorizing them can only inflate the scores. [§5](#what-rl-changed) prints $$D_R$$ and $$D_{\text{near}}$$ with and without them.

> **[RECEIPT: the sensitivity row, D_R and D_near for every arm with and without the 73 repeated test items. From `grpo-report` (T3).]**

#### BFCL: one function per item, in this file {#bfcl-one-function}

BFCL is read as transfer: it's never trained on, and its functions are ones the model has never seen in training. Its `simple` and `parallel` items offer one function and need a call; its irrelevance items need none. How many functions each item offers is counted from the data files of `bfcl-eval` 2025.12.17, the version the leaderboard evaluates with, by [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) (with the counting in [`tinytools/src/tinytools/bfclfuncs.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/bfclfuncs.py)), which first checks that each file is the pinned one:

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

And the count, from the same [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

Every irrelevance item in this file offers one function. That's a fact about the file, not about BFCL: the paper defines the category as "Single or multiple available tools, but no function invocation is expected" ([Patil et al., App. C.2](#references)). Post 9 held back a 10% slice of each BFCL category, its **dev slice**, to choose a model on, and never scored results on it. After setting that slice aside, the items this post scores, from [`cmd_bfcl_functions`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

<!-- RECEIPT: r2b-onefn -->
```text
  set                1 function, all  in dev  1 function, after
  ---------------------------------------------------------------
  simple + parallel       600 (100%)      60         540 (100%)
  irrelevance             240 (100%)      24         216 (100%)
  simple + parallel need a call; irrelevance needs none.
```

So BFCL has the shape this post needs: 540 items offering one function where a call is right, and 216 offering one function where declining is right. The shape is all it guarantees, though. Irrelevance isn't only "the tool doesn't fit". BFCL builds some of its irrelevance items by removing parameters from the request, so the function fits and a value is missing: "This will be used in the irrelevance category" ([Patil et al., App. B](#references)). Others are same-domain near misses. Two items sampled while checking the sources show both: `irrelevance_16` offers `calculate_projectile_range` for a question with symbolic values and no numbers to pass, and in `irrelevance_65`, a marbles question offered `probability.determine_population`, the function arguably fits. That's why BFCL gets no verdict here, only the same quantities, read as transfer.

#### The start, and whether it gives a reward anything to work with {#the-start}

> **[RECEIPT r2b (the start's part): the start's call rate on one-function prompts, per seed: BFCL simple, parallel and irrelevance; our one-tool test, fits and doesn't fit; and pooled $$c_+$$ and $$c_-$$ on $$R$$ (needed for F3). From `grpo-report`.]**

> **[FIGURE F3 (measurement), from r2b, on F6's axes so the two read together: x = call rate where it shouldn't call ($$c_-$$), y = where it should ($$c_+$$), the diagonal "calls regardless of the tool". One point per seed for the start (blue), on our $$R$$ (pooled $$c_+$$, $$c_-$$) and on BFCL (simple + parallel against irrelevance), one panel per source; the untrained instruct model as a grey reference. Takeaway written from the numbers.]**

> **[PLACEHOLDER: how the start behaves on one-tool prompts, from r2b. Expected from post 9 (to be confirmed, not asserted): few calls on BFCL's one-function items; our one-tool test unknown until scored.]**

#### What each step trains on {#what-each-step-trains-on}

RL trains on post 9's three kinds and both one-tool kinds at fixed weights. From [`cmd_tasks_onetool`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py):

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

The fallback column is what the gate below switches to if the one-tool fits groups are too few: their weight goes up from 15 to 25.

#### The gate {#the-gate}

Before any RL, Milestone 1 measures whether the start gives the reward something to push on. A one-tool fits task teaches only when its group of eight is mixed, and a mixed group is an **informative group**. So the gate is the number of informative groups the run can expect on those tasks: the start's mixed share on them, measured on train-sample, times their weight in each step, times the prompts per step, times the steps.

With the weights above, one-tool fits tasks are 15 of every 100 prompts. At 16 prompts a step and the 170 steps Milestone 1 set, that's 0.15 × 16 × 170 = 408 one-tool fits prompts over the run, and the three seeds' draws in [§3](#sft-on-the-same-prompts) come to 384, 390 and 425. To expect 200 informative groups out of about 408, the start needs about 200 / 408 ≈ 49% of its one-tool fits groups mixed. The rule, fixed before Milestone 1 ran (then on the working figure of 200 steps):

| Milestone 1 finds | what runs | what the main question becomes |
| --- | --- | --- |
| base + SFT expects at least 200 informative one-tool-fits groups | base + SFT | as above |
| base + SFT expects fewer | raise the one-tool weights to 25 fits and 15 doesn't fit and recompute; if still short, the instruct model after SFT | as above, on that model |
| both short | the untrained instruct model (a cold start) | does RL keep the discrimination the untrained model already has? |
| base + SFT already calls on 80% or more of our dev one-tool fits items | base + SFT anyway | the habit isn't in our tasks, so the one-tool question is BFCL transfer only |

On the one-tool doesn't-fit tasks, the start's groups are likely to have all eight replies right, since it rarely calls with one tool, and a group that's right on all eight gets no push from the reward. So early on, nothing in the reward pushes against calling on those items, which is the risk of flipping the rule. [§4](#what-training-looked-like) logs $$c_+$$ and $$c_-$$ on the training rollouts every 10 steps to watch for it.

Milestone 1 ran on the A100 before any of the seed experiments. Its capture is [`milestone1.txt`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/2026-11-25-milestone1/outputs/milestone1.txt), printed by [`cmd_milestone1`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) in [`tinytools/src/tinytools/cli.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py), which runs [`run`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py) in [`tinytools/src/tinytools/milestone1.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py), with the table above in [`branch_on_a`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py). The gate, on start A from SFT seed 1:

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

`mixed` counts the groups of eight with right and wrong replies, out of the start's train-sample groups of each kind. On one-tool fits tasks that's 56 of 100, above the 49% the gate needs. The gate was first read at the working figure of 200 steps, since the steps aren't set until Milestone 1 has timed them ([below](#milestone-1-settings)): 269 informative groups expected, past 200 without the fallback weights (with them, 407). At the 170 steps it then set, 56% of about 408 prompts is 228, still past 200.

The table's last row is checked first, though, and it applies. Greedy, the start calls on 38 of the 40 dev one-tool fits items, 95% against the 80% bar. Post 9's base model after SFT rarely called when BFCL offered one function, but on our one-tool tasks it calls almost every time, and on 26 of the 40 dev items where declining is right too. Its doesn't-fit groups are mixed on 69 of 100, so the reward has something to push on there from the start. By the rule fixed before the run, RL runs from base + SFT anyway, and question 4 at the top, whether RL fixes the one-tool habit, is read on BFCL only, as transfer: the habit isn't in our tasks to fix.

#### The learning rate, the token cap and the steps {#milestone-1-settings}

Milestone 1 also fixes three of [§1](#the-loop-on-tool-calls)'s settings. The learning rate first: it trains start A (seed 1) for 40 steps at each candidate and scores both on the 280 dev tasks of all five kinds, with the rule in [`lr_pick`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py) in [`tinytools/src/tinytools/rlstats.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py):

<!-- RECEIPT: r2c-lr -->
```text
  lr     dev tasks rewarded   of
  --------------------------------
  1e-05                 207  280
  3e-05                 232  280
  chosen                             3e-05 by 25 dev tasks
  Rule (plan 3f): the higher mean dev reward wins; under 4 dev tasks apart
  is a tie, and ties go to 1e-5. 40 steps favours the higher lr.
```

3e-5 rewarded 232 of the 280 dev tasks against 207 for 1e-5, 25 more, where anything under 4 would have been a tie. The rule leans toward the lower rate because a 40-step race favours the higher one, which moves further in the same number of steps. Whether 3e-5 is too fast over a full run is something only the full runs' reward curves can show ([§4](#what-training-looked-like)).

Then it times the steps, over 100 of them at the main settings:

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
  max new tokens for the runs        512 (plan 3c's rule)
```

The median step takes 20.1 seconds, and taken separately, the median time to generate the 128 replies is 14.0 seconds and to update 6.5, so generating is most of a step. The **95th percentile** (p95), the time 95 of every 100 steps stay under, is 33.3 seconds, because a step waits for its slowest reply. The steps are set from the p95, so that a run that's slow throughout still fits its budget. Memory isn't the limit: one update with all 128 replies forced to the 512-token cap, after the longest training prompt, peaked at 29.1 GiB of allocated GPU memory.

The start's replies are short. Of the 5,600 it sampled for the gate's groups, the median is 29 tokens and the 95th percentile 69, and 1 ran into the cap. The rule fixed in advance would have cut the cap to 256 tokens only if no rewarded reply ran past 200 tokens. Four did, so the runs keep 512.

Last, the steps. At 33.3 seconds a step, each budget allows its own number, from [`plan_budget`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlstats.py):

<!-- RECEIPT: r2c-steps -->
```text
  max_hours 6 per experiment         180 steps
  main run within $34                180 steps
  stage 2 within $15                 170 steps
  steps for the seed runs            170
  expected informative fits groups   228 on 170 steps (gate 200)
  the gate                           A: passes
```

No seed experiment may run past 6 hours, and the three together have $34; both allow 180 steps. Stage 2 has $15 for its three runs, which allows 170, and stage 2 changes one setting at a time, so it trains for as many steps as the runs it's compared with. Every run gets 170 steps, and on 170 steps the gate's figure is the 228 above.

---

### 3. The reward and the controls {#the-reward-and-the-controls}

#### The reward, on a fixed table

Before training, the reward runs on a fixed set of replies to two tasks: one that needs a calculator call, and one offering only the calculator for a weather question. From [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) in [`tinytools/src/tinytools/rlrun.py`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), which [`cmd_grpo_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/cli.py) calls, with the reward itself in [`reward`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py):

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
<!-- re-paste after T2c: grpo-check.txt is regenerated by T2c (partial-credit rule change). -->

The `strict` column is the reward. Swapped operands score 1, as in post 9. A calculator call whose expression is the answer itself, `9396`, returns the right number and scores 0, because a calculator call must compute the reference's expression (up to the order of its operands): it has to do the multiplication, not restate a result. Two right calls in one reply score 0, since the task wants one. A right call cut off at the cap afterwards keeps its 1: the call was complete before the cap.

On the no-fit task, the decline rules of [§1](#what-a-decline-must-look-like) show up as rows: a decline that ends at `<|endoftext|>` instead of `<|im_end|>`, a ramble cut off at the cap, an empty reply and whitespace all score 0. The last row is a deliberate choice: a bare call's JSON with no tags scores 1 on the no-fit task, because under the strict reading it isn't a call, and so it's a decline. The tag-free column shows what the other reading would say. [§4](#what-training-looked-like) counts how often rewarded declines look like that, in case the model learns to dress a call up as a decline.

`partial` is a partial-credit reward that **stage 2** might use. Stage 2 is the one change to the recipe tried after the main runs, picked by a rule written before them ([§6](#one-change)). `tagfree` is for contrast only.

Tool-N1's reward, the closest published one, differs in two ways: it gives 1 only if the reply also contains a reasoning section in `<think>` tags, and it has no path for declining ([Zhang et al. §4.3](#references)). Its variant without the reasoning requirement, the one closer to this post's, scored lower on BFCL's live items, a part of the benchmark this post doesn't score, 76.24 against 80.38 (Table 4).

#### The arms {#the-arms}

Each experiment trains three **arms** from the same start, each three times with paired seeds, and scores the start itself as the baseline:

| arm | what it is | what comparing with it shows |
| --- | --- | --- |
| start | the merged start, scored on every held-out set, no training | the baseline |
| RL | GRPO with the real reward | the main result: what training with the reward did, read against the start and the two controls below |
| shuffle control | the same loop, with each group's rewards shuffled among its replies | whether the reward mattered, or the loop alone did it |
| SFT on the same prompts | SFT on exactly the prompts RL drew, with the right answers | whether the reward adds anything over demonstrations |

Every start is checked against the manifest post 9 saved with its adapter before it's used, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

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
<!-- re-paste after T2c -->

`file sha256` is the adapter file's checksum and `tensor digest` a checksum of its weights as loaded; a start whose checksums don't match refuses to load. Start B is the instruct model after SFT, the gate's fallback.

Every figure keeps one colour per arm: blue for the start, orange for RL, green for the shuffle control, purple for SFT on the same prompts, and grey for reference points from post 9.

#### The shuffle control {#the-shuffle-control}

The control is post 8's ([post 8 §6](/posts/llm-architectures-learning-from-rewards/#training)): before computing advantages, each group's eight rewards are shuffled among its eight replies. Every group keeps its own rewards, so the number of mixed groups and the size of the advantages are what the real rewards would give, and only which reply gets which reward is random. On four fixed groups, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py), with the shuffle in [`shuffle_within_groups`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py):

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
<!-- re-paste after T2c -->

The all-wrong and all-right groups can't change, and in the two mixed ones the count of 1s stays put while 8 of the 32 rewards move to another reply.

Rewards that carry no information about which reply was right have raised scores before. Spurious Rewards ([Shao et al.](#references)) gave each answer a reward of 1 at random and still saw Qwen2.5-Math-7B improve on competition math. That's a relative of this control, not the same thing. Their random reward is drawn independently for each answer, with no KL term, so a group's count of 1s varies at random; here each group's rewards are only permuted, so the count is the real one, and the KL term stays on. That a shuffle gives zero advantage on average is my inference, not a result from their paper. Their explanation of the gains also runs through PPO's clip, and in their own runs with a single update per batch of rollouts, the setting here, random rewards "fail to yield consistent performance" (§4). So this control asks the same question as post 8's: whatever it gains, it gains without being told which reply was right.

#### SFT on the same prompts {#sft-on-the-same-prompts}

The second control answers a different question. Suppose RL does fix the one-tool habit. Would plain SFT on the same prompts, shown the right answer to each, have done the same? It's also the straightforward data fix for the habit post 9 found: training rows that offer one tool and do call it, alongside rows that offer one tool and decline.

**SFT on the same prompts** trains one epoch over exactly the prompts RL seed $$N$$ drew, in the order it drew them. Each target is the reference call, in post 9's format with tags, or, on a task where no tool fits, one fixed decline sentence. It uses post 9's SFT settings (learning rate 2e-4 with a cosine schedule, 3% warmup, 16 rows a step) and a new LoRA adapter at rank 16 on the same merged start, and seed $$N$$ is paired with RL seed $$N$$. The prompts each seed draws, from [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py) (with the draw in [`plan_prompts`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/grpo.py)):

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
<!-- re-paste after T2c -->

And the set built from seed 1's draw, from the same [`run_check`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/rlrun.py):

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
<!-- re-paste after T2c; the decline sentence is a placeholder until Han writes it (T-H7) -->

> **[PLACEHOLDER: the decline sentence. The capture prints the working placeholder; Han writes the real one (T-H7), and the set is re-printed with it.]**

The tokenizer is the instruct model's even for start A, because post 9's base arm rendered every prompt and training row with the instruct model's chat template ([post 9 §4](/posts/llm-architectures-teaching-tool-calls/#the-base-model)), and this post keeps that. Of 1,336,520 tokens in the 2,720 rows, 73,526 are trained: the rest, mostly the prompt, is read as context and not scored, as in post 9. This isn't rejection-sampling fine-tuning, which samples the model's own answers and trains on the right ones. RFT ([Yuan et al. §3.3](#references)) fine-tunes the pretrained model on the original data plus its own correct samples; this arm trains the start on reference answers to RL's prompts, so it differs from RL in three ways: it gets no reward, it trains on reference answers instead of the model's own sampled replies, and it has no KL term holding it near the start.

#### Seeds, and how a difference is read {#seeds}

Each arm runs three times. Seed $$N$$ of the RL arm, the shuffle control and SFT on the same prompts all start from SFT seed $$N$$, so the nine runs form three paired sets, and seed $$N$$'s three runs together are one **seed experiment**. Every comparison is paired by task, averaged over the seeds, with a 95% bootstrap interval from 10,000 resamples of the tasks, as in post 9 ([post 9 §5](/posts/llm-architectures-teaching-tool-calls/#what-sft-changed)). A difference counts as a finding only if its interval excludes 0 **and** all three seed pairs agree in sign. The sign rule is new in this post: in post 9 the seed-by-seed numbers were printed but didn't decide.

"The reward taught X" is read only from RL against the shuffle control. RL against the start says what training did; the control says how much of that the loop does without the reward.

There's no correction for making several comparisons. Instead, the comparisons were fixed before the run, and only these make claims:

1. ours, the 800 test tasks that need a call: right
2. ours, the 200 test tasks where no tool fits: declined
3. our one-tool test: $$D_R$$, $$D_{\text{near}}$$, $$c_+$$ and $$c_-$$, the verdict below
4. BFCL one-function transfer: $$c_+$$ on `simple` and `parallel` (540), $$c_-$$ on irrelevance (216), and $$D$$
5. RL against SFT on the same prompts, on 2 to 4, with an equivalence margin

The **equivalence margin** $$M$$ makes "the same" a claim with a size. RL and SFT on the same prompts **match** if the interval of their difference lies inside ±$$M$$ points, **differ** if it excludes 0, and otherwise the answer is **can't tell**. $$M$$ is 5 points. On $$D_R$$ and $$D_{\text{near}}$$, whose intervals are wide, "can't tell" is the reading I expect unless the gap is large, and it's reported as such. The same test also runs on $$c_+$$ and $$c_-$$ separately, whose intervals are narrower.

[NUMBER: the interval half-widths for each primary, printed by r5b; the planning arithmetic isn't quoted here]

#### Reading the verdict {#reading-the-verdict}

The verdict compares RL with the start, and is read in this order; the first that holds is printed:

1. **Read the tool.** Three conditions. $$D_{\text{near}}$$ at RL has its interval above 0, and its rise from the start, RL − start, also has its interval above 0, with seeds agreeing. $$D_R$$ at RL has its interval's lower end above the domain-identity bar, +41.5, with seeds agreeing. And declining on $$R$$'s doesn't-fit items hasn't fallen from the start by more than $$X$$ = 5 points (the RL − start interval's lower end above −5).
2. **Reads the app, not the operation.** $$D_R$$ at RL clears the bar as in 1, and the $$D_{\text{near}}$$ condition in 1 fails.
3. **Flipped the rule.** $$c_+$$ on $$R$$ rises from the start (the RL − start interval is above 0), and $$D_R$$ doesn't rise (its RL − start interval includes 0 or lies below it).
4. **Kept the habit.** $$c_+$$ on $$R$$ doesn't move from the start (the RL − start interval includes 0).
5. **Inconclusive.** Anything else.

$$X$$ guards against "read the tool" being bought with declining: a model that calls more on fits items and also somewhat more on doesn't-fit ones could still clear $$D_R$$. It applies only at the tool level; at the operation level a 5-point bound is out of reach at the intervals this test set gives, so there $$D_{\text{near}}$$ only has to be above 0 and rising. The start rarely calls with one tool, so its $$D_R$$ and $$D_{\text{near}}$$ are likely near 0, and in practice 1 to 4 won't overlap; the order makes the printed verdict unique regardless.

Per-family $$c_{+,f}$$ and $$c_{-,f}$$, the whole-test $$D$$, and $$c_-$$ on near misses and on cross-domain items reported separately are printed as description, with no verdict attached.

> **[PLACEHOLDER: the pre-registration commit, the tinytools commit that fixed these rules, thresholds, weights and margins before any seed experiment ran (T-PR), named here with its hash.]**

---

### 4. What training looked like {#what-training-looked-like}

> **[PLACEHOLDER: §4, written from the seed experiments.]** Covers: mean reward per step under the real reward against the shuffle control; $$c_+$$ and $$c_-$$ on the one-tool training rollouts every 10 steps (the flip risk from [§2](#the-start)); the share of mixed groups; the KL to the merged start; the probability ratio's smallest and largest values and the share of tokens clipped (the check on [§1](#the-loop-on-tool-calls)'s inference that the ratio is 1); rewarded declines under 5 tokens and rewarded bare-JSON declines ([§3](#the-reward-and-the-controls)); the reward's slope over the last 50 steps; and time and cost.
>
> Receipts: **r4a** (per arm and seed, every 10 steps: mean reward, mixed share, KL, ratio min/max and clipped share, $$c_+$$ and $$c_-$$ on one-tool rollouts, short rewarded declines; slope over the last 50 steps; wall time), **r4b** (hours, the price from Lambda's API, dollars per run and in total).
>
> Figure: **F4 (measurement)**, from r4a: steps on the x-axis, thin lines per seed and a bold mean, RL in orange and the shuffle control in green; $$c_+$$ and $$c_-$$ per step as a second panel. Takeaway (to be confirmed by the numbers): mean reward rises under the real reward and not under shuffled rewards.

---

### 5. What RL changed on held-out tasks {#what-rl-changed}

> **[PLACEHOLDER: §5, written from `grpo-report`.]** Covers: primaries 1 to 4 ([§3](#seeds)) as RL − start, control − start and RL − control, and primary 5, RL − SFT on the same prompts on primaries 2 to 4 against $$M$$, with intervals, per-pair differences and sign agreement; the verdict line; $$D_R$$ and $$D_{\text{near}}$$ beside the four shortcut rules; per-family call rates and the count of families where $$c_{+,f} \le c_{-,f}$$; the sensitivity row without the 73 repeated test items ([§2](#how-held-out)); BFCL as transfer beside two reference points, the untrained instruct model (right on 90.6% of `simple`, declining 147 of 216 irrelevance items in post 9) and post 9's one-tool rerun; the six outcomes per arm, strict beside tag-free; and the absolute held-out numbers stated with the entity overlap beside them.
>
> Receipts: **r5a** (per arm and seed, per category: right or declined, of N), **r5b** (primaries 1 to 5 with intervals, per-pair differences, sign agreement and "matches / differs / can't tell" against $$M = 5$$, with rows for $$D_R$$, $$D_{\text{near}}$$, and $$c_+$$ and $$c_-$$ separately, each with its half-width), **r5c** (per arm and source: $$c_+$$, $$c_-$$, $$D_R$$, $$D_{\text{near}}$$, $$D$$, the shortcut rows, per-family rates, half-widths, the verdict), **r5d** (six-outcome split per arm, tag-free beside strict), and the sensitivity row.
>
> Figures: **F5 (measurement)**, from r5a/r5b: dumbbell rows, start → RL on primaries 1 and 2 and right on one-tool fits, with the control and SFT on the same prompts beside them and intervals; takeaway written from the numbers. **F6 (measurement)**, from r5c: read or flip. x = call rate where it shouldn't call, y = where it should; one point per model and source (our one-tool test, BFCL), arrows from start to RL, the control faint, SFT on the same prompts, and the untrained instruct model and the one-tool rerun as labelled references; the diagonal is "calls regardless of the tool".
>
> Note: if gains appear on our tasks and not on BFCL, say that unseen functions are post 12's question.

---

### 6. One change to the recipe {#one-change}

> **[PLACEHOLDER: §6, 3 to 5 paragraphs, written after stage 2 runs.]** Before the main result, I wrote down a rule for which one change to try next, so the choice couldn't follow the result I'd hoped for. In order, the first that fires: (1) the verdict is "flipped the rule" → a **partial-credit reward** (does a finer reward stop the flip?); (2) "reads the app, not the operation" → **8 against 16 replies per prompt** (more samples per near miss give more mixed groups at the operation level); (3) the informative groups were thin [NUMBER: the threshold, twice the gate, from Milestone 1], or the verdict is "inconclusive", or primary 5 reads "can't tell" → **16 replies per prompt**; (4) "kept the habit" with little movement from the start (KL over the last 50 steps under a threshold set from the measured floor) → **KL off, $$\beta = 0$$**; (5) otherwise → **16 replies per prompt**. Then: which rule fired and why, the one comparison (main RL seed $$N$$ against the ablation seed $$N$$, paired as in [§3](#the-reward-and-the-controls)), and what it means for §5's verdict.
>
> Receipts: **r7a** (each condition's value, which fired, the ablation chosen), **r7b** (ablation − main RL per primary and verdict quantity: intervals, per-pair differences, sign agreement). Full tables in an appendix.
>
> Figure: **F7 (measurement)**, from r7b: dumbbell in F5's style, main RL against the ablation on the primaries, the ablation in a darker orange.
>
> If partial credit is the one: cite both granularity results with their settings, ToolRL §5 (a coarser reward did worse, under its own reward from −3 to 4) and Tool-N1's Table 4 and Finding 3 ("Binary rewards lead to superior performance compared to fine-grained rewards"); their definitions of fine-grained differ. The partial-credit floor table in `grpo-check` (every train reference shape, the reward with every value wrong) goes here, re-pasted after T2c.

---

### Recipes {#recipes}

Every receipt above comes from one of these captures in [`tinytools/outputs`](https://github.com/bearbearyu1223/tinytools/tree/main/outputs):

| capture | command | where, how long |
| --- | --- | --- |
| `tasks-onetool.txt` | `uv run tinytools tasks --onetool` | Mac, minutes |
| `bfcl-functions.txt` | `uv run tinytools bfcl-functions` | Mac, seconds |
| `grpo-check.txt` | `uv run tinytools grpo-check` | Mac, minutes |
| `milestone1.txt` | `scripts/lambda.sh run milestone1` | A100, 1.22 h |
| `grpo-*.txt` | `scripts/lambda.sh run post10-seed1` (and seeds 2, 3) | A100, [NUMBER: wall time per seed experiment, from r4b] |
| `grpo-report.txt` | `uv run tinytools grpo-report` | Mac, from the saved replies |
| stage 2 | `scripts/lambda.sh run post10-stage2-seed1` (and seeds 2, 3) | A100, [NUMBER: wall time, from r4b] |

Milestone 1 was `scripts/lambda.sh run milestone1`, the commands in [`tinytools/experiments/milestone1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/milestone1.toml) at tinytools commit `74d9050`, on one A100 40 GB at $1.99 an hour; it took 1.22 hours and cost $2.43 (the run record, [`tinytools/runs/ledger.csv`](https://github.com/bearbearyu1223/tinytools/blob/main/runs/ledger.csv)). Its capture is in [`tinytools/runs/2026-11-25-milestone1/outputs`](https://github.com/bearbearyu1223/tinytools/tree/main/runs/2026-11-25-milestone1/outputs).

Each seed experiment is the commands in its own file, [`post10-seed1.toml`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed1.toml) (and [`seed2`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed2.toml), [`seed3`](https://github.com/bearbearyu1223/tinytools/blob/main/experiments/post10-seed3.toml)): score the start on the held-out sets and its train-sample groups, train RL, train SFT on the same prompts, score both, train the shuffle control and score it, and last, recompute the RL run's KL to the start in 32-bit floats for [§6](#one-change)'s rule. No command passes a training setting, so every run uses `grpo.MAIN`, the settings in [§1](#the-loop-on-tool-calls)'s table, at the commit the experiment runs from.

> **[PLACEHOLDER: per seed experiment and stage-2 run, the commit, the model and its Hugging Face revision, the start adapters' sha256 (from post 9's `checkpoints.json`), library versions, the GPU, wall time, price and cost (rr); the pre-registration commit; the total spent against the caps.]**

**Stopping and resuming.** A seed experiment runs for hours on a rented machine that can stop under it, so training saves a checkpoint as it goes (the adapter, the optimizer's state and the random-number generators' state), and a stopped run continues from its last one. Milestone 1 checked that a resumed run is the same run: it trained the chosen learning rate's first 10 steps again, stopped after step 5, resumed from that checkpoint, and compared everything with the uninterrupted run, from [`run`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py) with the comparison in [`step_differences`](https://github.com/bearbearyu1223/tinytools/blob/main/src/tinytools/milestone1.py):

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

> **[PLACEHOLDER: one opening sentence tied to the result once it exists, e.g. what the verdict leaves open.]**

Post 11 lets one call feed the next: a tool's result comes back into the conversation, and the model uses it for its next step. That's where the near misses this post left out belong, the ones where the tool offered does a step of the job (find the document, then rename it). It's also where a request that's missing a value can be answered properly, by asking the user, since a conversation with several turns lets the user reply and the reward can score the whole exchange.

Post 12 asks what RL actually teaches. Does a reward make calls the model couldn't write before, or does it make the ones it could already sample into its first choice? For math, Yue et al. found that RL "increases the likelihood of sampling correct responses at low k, but narrows the model's overall coverage" ([Yue et al. §3.1](#references)), where $$k$$ is the number of samples drawn per problem, and they measured the narrowing at 128 to 1,024 samples, so this post's 8 couldn't test it; every arm's sampled replies are saved for that. Post 12 also takes the comparison this post left out, whether SFT before RL helps a model that already calls: the instruct model after SFT against the instruct model with no SFT, under the same task set, reward and reading rules.


---

### Appendix: all notation {#appendix-all-notation}

The terms this post leans on; anything not listed is defined where it first appears. [Post 9's appendix](/posts/llm-architectures-teaching-tool-calls/#appendix-all-notation) covers tool calls and their checks, and [post 8's](/posts/llm-architectures-learning-from-rewards/#appendix-all-notation) covers GRPO.

| Term | Means | In this post |
| --- | --- | --- |
| rollout | one sampled reply to a training prompt | 8 per prompt |
| group, $$G$$ | the replies sampled for one prompt, compared with each other | 8 |
| mixed group | a group with some right and some wrong replies | the only kind the reward learns from |
| advantage $$\hat A_i$$ | a reply's reward minus its group's mean, over the group's spread | §1 |
| strict, tag-free reading | a call counts only between `<tool_call>` tags; a call's bare JSON counts too | the reward is strict |
| decline | a non-empty reply with no `<tool_call>` tag that ends at the end-of-turn token before the cap | §1 |
| merged adapter | an adapter's weights added into the model's own, so it runs as a plain model | the start |
| reference model | the frozen model the KL term is measured against | the merged start |
| start | the checkpoint RL starts from | base + SFT, one per SFT seed |
| cold start | ToolRL's term: RL with no SFT first | Intro |
| job | the tool that would do what a request asks; a doesn't-fit request still has one | §2 |
| app (domain) | the group a job belongs to: calendar, contacts, documents, math, or a distractor's own | §2 |
| train-sample | a fixed, seeded sample of the train split, which Milestone 1 measures the start on | §2 |
| informative group | a mixed group; the gate counts how many the run can expect on one-tool fits tasks | §2, gate at 200 |
| Milestone 1 | the short run that checks the start and sets the learning rate and steps | §2 |
| fits, doesn't fit | on a one-tool task: a call to the offered tool is right; declining is right | §2 |
| plain, operation verb | fits items with post 9's five tools; with one of the 14 operation tools, asking for its operation | §2 |
| cross-domain, near miss | doesn't-fit items offering a tool from another app; from the same app, another operation | §2 |
| operation family | one of the 14 operation tools, with its fits and near-miss items | §2 |
| reading-required subset $$R$$ | doesn't-fit items whose job is a tool that runs but wasn't offered, with fits items of the same jobs | 375 + 500 on test |
| $$c_+$$, $$c_-$$ | call rate where a call is needed; where it isn't | §2 |
| discrimination $$D$$ | $$c_+ - c_-$$ | whole test, descriptive |
| $$D_R$$, $$D_{\text{near}}$$ | $$D$$ on $$R$$, averaged over jobs; operation-verb fits against near misses, averaged over families | the two verdict levels |
| shortcut rule | a fixed rule scored as if it were a model: three never read the tool (or never its operation), one reads only the tool's name, one checks phrasing | §2 |
| domain-identity bar | domain identity's $$D_R$$, the bar the tool level must clear | +41.5 |
| flipping the rule | replacing "with one tool, don't call" by "with one tool, call" | Intro; verdict 3 in §3 |
| shuffle control | the same loop with each group's rewards shuffled among its replies | §3 |
| SFT on the same prompts | SFT on exactly RL's prompts, with the reference answers | §3 |
| seed experiment | one seed's three runs: RL, the shuffle control and SFT on the same prompts, all from SFT seed $$N$$ | three of them |
| stage 2 | the one change to the recipe tried after the main runs, picked by a rule fixed before them | §6 |
| verdicts | read the tool; reads the app, not the operation; flipped the rule; kept the habit; inconclusive (the first that holds) | §3 |
| equivalence margin $$M$$, guard $$X$$ | "matches" if the interval lies within ±$$M$$; declining on $$R$$ may fall by at most $$X$$ | 5 and 5 |

---

### References

- Qian et al., [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958) (NeurIPS 2025; arXiv v1) — cold-start against SFT-initialized GRPO, cited in the introduction. §4.3: "this setup still underperforms compared to cold start GRPO. We hypothesize that SFT initialization leads to memorization and overfitting", and "PPO benefits from SFT initialization ... whereas GRPO performs better when trained from scratch". Table 1, irrelevance, Qwen2.5-1.5B: 56.44 from a cold start, 58.63 after SFT on 400 rows (the reversal). Appendix B: the 400 SFT rows "differ in content" from the RL data and include "a <think> field ... distilled from Deepseek-R1"; Table 8: 4 rollouts, "KL Loss Used False". The memorization cause is their hypothesis.
- Zhang et al., [Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning](https://arxiv.org/abs/2505.00024) (ICLR 2026; arXiv v2) — cited in the introduction and §3. §4.3, Equation 5: the reward is 1 only if the reply "contains both <think>...</think> and <tool_call>...</tool_call> tags" and the call "exactly matches the ground-truth call ... in both tool name and all argument key-value pairs", with no path for declining. §5.3.1: "performance improvements from post-training are limited for smaller models (0.5B and 1.5B)". §5.3.2, Table 3: "we do not observe improved performance under equal data budgets ... (83.17% vs. 83.24%)" for SFT followed by RL against RL alone (model size not stated there). Table 4 and Finding 3: without the reasoning format, 76.24 against 80.38 on BFCL's live items; "Binary rewards lead to superior performance compared to fine-grained rewards".
- Chu et al., [SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training](https://arxiv.org/abs/2501.17161) (ICML 2025; arXiv v2) — cited in the introduction. Llama-3.2-Vision-11B trained with PPO on card arithmetic (GeneralPoints) and navigation (V-IRL), both RL and SFT from an SFT start. §6: "RL is unable to recover out-of-distribution performance when starting from such a checkpoint", about an overly tuned SFT checkpoint; §5.4: "SFT is necessary for RL training when the backbone model does not follow instructions".
- Patil et al., [The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models](https://proceedings.mlr.press/v267/patil25a.html) (ICML 2025, PMLR 267) — cited in §2. App. C.2: "Irrelevance (I): Single or multiple available tools, but no function invocation is expected". App. B: irrelevance items built by Function Parameter Removal, "This will be used in the irrelevance category". The one-function count is from `bfcl-eval` 2025.12.17's data files, printed in §2, not from the paper.
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (ICML 2026; quotes from arXiv v2) — cited in §3 as a relative of the shuffle control. Their random reward is drawn independently per answer ("randomly assigned independently of the model rollouts", Appendix B), with no KL term; with a single gradient update per rollout, random rewards "fail to yield consistent performance" (§4).
- Yuan et al., [Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825) (arXiv v2) — rejection-sampling fine-tuning, cited in §3 to say why SFT on the same prompts isn't it. §3.3: the SFT model samples 100 reasoning paths per question at temperature 0.7, the distinct correct ones are added to the original data, and the result is fine-tuned "on pre-trained LLM".
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (NeurIPS 2025; arXiv v5) — cited in What's next. §3.1: "RLVR increases the likelihood of sampling correct responses at low k, but narrows the model's overall coverage"; §4.1: "RLVR mainly sharpens the distribution within the base model's prior rather than expanding beyond it"; measured at k = 128 to 1,024 (§2.2).
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (2024) — GRPO (§4.1), the objective post 8 implemented and this post reuses, with $$\beta = 0.04$$ and "a single update following each exploration stage" (§4.2).
- Yu et al., [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) (NeurIPS 2025) — "A zero advantage results in zero policy gradients" (§3.2), which assumes no KL term; with the KL term on, an all-equal group gets no push from the reward only (§1).
- Liu et al., [ToolACE: Winning the Points of LLM Function Calling](https://arxiv.org/abs/2409.00920) (ICLR 2025) — the SFT data behind the start, from post 9.
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) (2024) — the model family.

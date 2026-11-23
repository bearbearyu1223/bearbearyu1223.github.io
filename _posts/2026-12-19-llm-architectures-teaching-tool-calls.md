---
title: "LLM Architecture Refresh [9]: Teaching a Small Model to Call Tools"
date: 2026-12-19 09:00:00 -0800
categories: [LLM Architecture Refresh, Tool Use]
tags: [tool-calling, function-calling, sft, bfcl, toolace, lora, qwen, pytorch]
description: >-
  A language model can't run a calculator or open a calendar. It writes text,
  and a program reads it. In this post I look at what a tool call is, how a
  program checks one without a person, how well a small Qwen2.5 model calls
  tools before any training, and what supervised fine-tuning on ToolACE's
  demonstrations changes, measured against a control trained on random calls
  so the format can be told apart from the skill.
math: true
pin: false
published: false
---

> **Provisional draft, for review on 2026-11-21.** Every number below comes from **Qwen2.5-0.5B-Instruct on my Mac** (fp32 and greedy decoding, both printed in each capture's Setup), and that model is only the comparison row. The post's own model, 1.5B or 3B, will be picked by the rule in [Setup](#setup), and every result after training comes from GPU runs that haven't been made yet. §3 includes BFCL, a public benchmark, scored the same way on the same model on its eval items (every item except the slice held back for Milestone 0), and [§5](#what-sft-changed) and [§6](#ready-for-rl) are outlines: they say what will be measured, with no numbers and no predicted results.
{: .prompt-warning }

## Before a reward, a call

[Post 8](/posts/llm-architectures-learning-from-rewards/) trained a model on a score instead of an answer. Qwen2.5-0.5B-Instruct wrote eight answers to each multiplication problem, a program marked each one 1 or 0, and GRPO (Group Relative Policy Optimization) pushed the model toward the answers that beat their group's average. The lesson I kept coming back to was a limit. Training can only push toward a right answer the model already writes on some of its tries, and a group where all eight answers score the same gives no push at all ([post 8 §2](/posts/llm-architectures-learning-from-rewards/#a-checkable-task), [§4](/posts/llm-architectures-learning-from-rewards/#groups-and-advantages)).

Post 8 ended with a plan. The next posts use the same loop to teach a small model to call tools, where a program can check whether a call was right, and this one starts from demonstrations: "training on examples of good tool calls the way the earlier posts trained on answers, so that the model writes calls often enough for a reward to have something to reinforce" ([post 8, What's next](/posts/llm-architectures-learning-from-rewards/#whats-next)). So this post owes a measured answer to "often enough".

A **tool** is a program the model can ask to have run for it: a calculator, a contact list, a calendar, a document search. The model can't run anything itself. It reads text and writes text, so a **tool call** is a piece of text in a shape a program can read, naming a tool and the values to give it. Getting one right takes three things: writing that shape at all, picking the right tool, and filling in its values from the request.

That gives this post its questions. What is a tool call, physically? How does a program check one without a person? How well does a small model call tools before any training, and where does it go wrong? What does training on demonstrations change: the shape, the choice of tool, or the values? And afterwards, does the model write right calls on some tries and wrong ones on others, which is what post 8's loop needs?

### The short version {#the-short-version}

[PENDING: the short version is written once §5 and §6 have numbers. What follows is what the comparison row can say so far.]

A tool call is text. The tool list goes into the prompt as text, the model writes a call as text, and a program parses it, runs the tool and writes the result back into the conversation, again as text ([§1](#what-a-tool-call-is)). Nothing in the model changes to make that happen.

A program can check a call two ways: compare it with a reference call written down in advance (**exact match**), or run both and compare what they return (**execution match**). Execution match forgives harmless differences, like `27 * 348` for `348 * 27`, and it's the check post 10 will use as its reward ([§2](#checking-a-call)).

Before any training, the 0.5B comparison model gets 518 of our 1,000 test tasks right. When a task needs a call, its most common mistake is wrong arguments, not a malformed call, and when no tool fits it calls one anyway on 106 of 200 ([§3](#before-training)). On the 900 eval items of BFCL (the Berkeley Function Calling Leaderboard, a public benchmark) that need a call it's right on 632, and on its 216 irrelevance items it declines 98 times, 6 of them only because the reply was cut off before writing a call; BFCL's prompt here isn't the leaderboard's, so these aren't leaderboard scores. [PENDING: the post's model's numbers.]

The training is **supervised fine-tuning** (SFT): showing the model conversations and training it to write the replies in them, here on ToolACE, a public set of tool-calling conversations generated by language models. Beside it I train a **control**: the same conversations with every call replaced by a call to a tool drawn at random from the row's own list, with values copied from other rows. It keeps the format and breaks the link between the request and the call. Each trained model is compared with the untrained one: what SFT taught is read only from SFT against the untrained model, and the control shows what training on random calls does by itself ([§4](#sft-and-the-control), [§5](#what-sft-changed)).

[PENDING: §5's three effects and §6's mixed-group measure, once measured.]

### Setup {#setup}

The code is a project of its own, `tinytools`, which doesn't have a public home yet. Every number this post quotes is printed by one of its commands, and each block of output, a **receipt** as in post 8, names the file and function it comes from. From the project folder:

```bash
uv sync
uv run tinytools tasks            # generate our tool tasks and count them
uv run tinytools check-demo       # three calls, checked two ways
uv run tinytools toolace-stats    # what's in ToolACE, and how it converts
uv run tinytools toolace-convert  # write the converted rows
uv run tinytools sft-data         # the two training sets: real and control
uv run tinytools score --model Qwen/Qwen2.5-0.5B-Instruct --split test
scripts/lambda.sh run milestone0  # Milestone 0, on a rented GPU (below)
```

**The model.** The post's model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), trained with LoRA at rank 16 ([post 6](/posts/llm-architectures-lora/)). The candidates were it and [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), with [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), post 8's model, scored as one comparison row. The model carries into posts 10 and 11, and post 11's tasks take several steps, which is why 0.5B wasn't a candidate. Before anything was trained, a cheap first run, which I call **Milestone 0**, scored each candidate on a separate development set of tasks that no published number uses, and a fixed rule was to pick the smaller model that still leaves room: one whose greedy answers aren't already nearly all right, and which gives a mix of right and wrong answers on enough tasks for post 10's reward to work with. It runs on one rented A100 GPU (40 GB, from Lambda), as the commands in `tinytools/experiments/milestone0.toml`, with a hard limit of 4 hours and a $10 cap; the runner terminates the machine through Lambda's API when the run ends, however it ends. No model met the whole rule, so the choice came back to me; [§3](#choosing-the-model) has the rule, the verdict and what picking 1.5B gives up. One licensing note: 0.5B and 1.5B are Apache-2.0, while 3B is under the Qwen Research licence, "FOR NON-COMMERCIAL PURPOSES ONLY", and anything derived from it has to carry that notice ([3B model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)).

**Decoding.** Greedy decoding and sampling at temperature $$T$$ mean what they meant in [post 8 §2](/posts/llm-architectures-learning-from-rewards/#a-checkable-task). This draft's numbers are greedy on the Mac; the published ones will all come from one engine (tinytools' batched generation, `tinytools/src/tinytools/engine.py`) on one A100 GPU, and never mix Mac and GPU numbers in one comparison.

### Table of Contents

[The short version](#the-short-version) above has the findings without the derivations.

1. [What a tool call is](#what-a-tool-call-is)
2. [Checking a call without a person](#checking-a-call)
3. [How well it calls tools before training](#before-training)
4. [What SFT trains, and the control](#sft-and-the-control)
5. [What SFT changed](#what-sft-changed)
6. [Is it ready for a reward?](#ready-for-rl)

Then [what's next](#whats-next) and [all notation](#appendix-all-notation) at the end.

---

### 1. What a tool call is {#what-a-tool-call-is}

A tool call has three parts: a list of tools in the prompt, a call the model writes, and a program that reads the call and does what it says. Only the middle one is the model's.

Both the list and the call are written in **JSON** (JavaScript Object Notation), a plain-text format for nested data: names in double quotes paired with values, inside curly braces, like `{"name": "calculator"}`, with lists in square brackets. Each tool in the list is described by a **schema**: its name, a sentence on what it does, and its **parameters**, the values it takes, each with a type (a string of text, an integer, a list) and a description, plus which ones are required. The values the model fills in for a particular call are its **arguments**. A **function** is the same thing as a tool here; the papers and Qwen's documentation use both words.

The prompt is assembled by the model's **chat template**, the markers an instruct model was trained with that wrap each turn of a conversation ([post 8 §1](/posts/llm-architectures-learning-from-rewards/#sequence-log-probability)). Qwen2.5's template has a tool-calling form: the tool list goes into the system turn, between `<tools>` and `</tools>`, and the model is asked to write each call as JSON between `<tool_call>` and `</tool_call>` ([Qwen docs, function calling](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)). Those angle-bracket pairs are **XML tags**, markers that open and close a stretch of text so a program can find it. Qwen's technical report mentions "adding two new tokens for tool functionality" to the vocabulary, and the documentation says "Qwen2.5 were pre-trained with various types of templates that could support function calling" ([Qwen2.5 report §2](https://arxiv.org/abs/2412.15115); [Qwen docs](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)). So the instruct model has seen this shape before anyone here trains it.

Here's one of our test tasks exactly as the model reads it, from `cmd_score` in `tinytools/src/tinytools/cli.py` (its helper `_r1` prints this part):

<!-- RECEIPT: r1a -->
```text
  The templated prompt, exactly as the model reads it (Qwen2.5's
  chat template; long lines broken with a trailing \; unbroken copy
  in outputs/r1-prompt.txt):

    <|im_start|>system
    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
    The current time is 2026-03-11 09:30, Wednesday.

    # Tools

    You may call one or more functions to assist with the user query.

    You are provided with function signatures within <tools></tools> XML \
    tags:
    <tools>
    {"type": "function", "function": {"name": "get_calendar_event", \
    "description": "Look up events on the user's calendar by date, by \
    words in the title, or both. Give at least one.", "parameters": \
    {"type": "object", "properties": {"date": {"type": "string", \
    "description": "The day, as YYYY-MM-DD."}, "title": {"type": \
    "string", "description": "Words that appear in the event's \
    title."}}, "required": []}}}
    {"type": "function", "function": {"name": "calculator", \
    "description": "Evaluate an arithmetic expression and return the \
    number. Use Python syntax: numbers, + - * / ** % and parentheses, \
    e.g. \"(3 + 4) * 2\".", "parameters": {"type": "object", \
    "properties": {"expression": {"type": "string", "description": "The \
    arithmetic expression."}}, "required": ["expression"]}}}
    {"type": "function", "function": {"name": "create_calendar_event", \
    "description": "Add an event to the user's calendar.", "parameters": \
    {"type": "object", "properties": {"title": {"type": "string", \
    "description": "The event's title."}, "date": {"type": "string", \
    "description": "The day, as YYYY-MM-DD."}, "start_time": {"type": \
    "string", "description": "Start time, 24-hour HH:MM."}, \
    "duration_minutes": {"type": "integer", "description": "Length in \
    minutes. Default 60."}, "attendees": {"type": "array", "items": \
    {"type": "string"}, "description": "Names of the people invited."}}, \
    "required": ["title", "date", "start_time"]}}}
    </tools>

    For each function call, return a json object with function name and \
    arguments within <tool_call></tool_call> XML tags:
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call><|im_end|>
    <|im_start|>user
    Add "Coffee chat" to my calendar on the 4th of next month at 2:30pm \
    for three hours.<|im_end|>
    <|im_start|>assistant


  prompt tokens                      540
    the tool list (<tools> block)    388
    the whole tools section          460
    tokens straddling those edges    1
```

The prompt is 540 tokens, and 388 of them are the tool list. The whole tools section, 460 tokens, is that list plus the `# Tools` instructions around it, and one token straddles an edge of those spans, part inside and part outside, so neither count includes it. The request itself is one line near the end. The system turn also carries a **frozen clock**: every task pretends it's Wednesday 2026-03-11 at 09:30, so "next month" has one right answer and a run next year scores the same.

The model's reply, and what the program does with it, from the same function:

<!-- RECEIPT: r1b -->
```text
  raw reply (up to the end-of-turn token):
    <tool_call>
    {"name": "create_calendar_event", "arguments": {"title": "Coffee \
    chat", "date": "2026-03-14", "start_time": "14:30", \
    "duration_minutes": 3}}
    </tool_call>
  parsed call:
    {"name": "create_calendar_event", "arguments": {"title": "Coffee \
    chat", "date": "2026-03-14", "start_time": "14:30", \
    "duration_minutes": 3}}
  the tool's result, fed back as the next turn:
    <|im_start|>user
    <tool_response>
    {"created": {"id": "evt-079", "date": "2026-03-14", "start_time": \
    "14:30", "duration_minutes": 3, "title": "Coffee chat", "attendees": \
    []}}
    </tool_response><|im_end|>
  reference call:
    {"name": "create_calendar_event", "arguments": {"title": "Coffee \
    chat", "date": "2026-04-04", "start_time": "14:30", \
    "duration_minutes": 180}}
  outcome                            wrong arguments
  exact match / execution match      no / no
```

The model wrote a well-formed call to the right tool, and got two arguments wrong. "The 4th of next month" became `2026-03-14` where the reference has `2026-04-04`, and "three hours" became `3` minutes where the reference has `180`. The program has no idea. It **parses** the text, which means reading it into a structure it can use (a tool name and a set of named arguments), runs `create_calendar_event` with exactly those arguments, and writes the result back into the conversation as a new turn (Qwen2.5's template puts it in a user turn), between `<tool_response>` tags, for the model to read next.

![A diagram of one tool call's round trip, in five numbered boxes, with a program on the left, which builds the prompt, parses the reply and runs the tool, and the model on the right, which reads text and writes text. Box 1, the program: the chat template puts the tool list and the request into one prompt, shown as text: the system turn with the frozen clock line "The current time is 2026-03-11 09:30, Wednesday.", the tools section with three tool entries (get_calendar_event, calculator, create_calendar_event) bracketed as the tool list, the instruction to return each call within tool_call tags, and the user's request "Add "Coffee chat" to my calendar on the 4th of next month at 2:30pm for three hours." bracketed as the request. Two bars under it compare 540 tokens in the prompt with 388 of them, the tool list. An arrow labelled text leads to box 2, the model: the model writes text, its reply between tool_call tags naming create_calendar_event with title "Coffee chat", date "2026-03-14", start_time "14:30" and duration_minutes 3, with the note that it picks create_calendar_event, one of the 3 tools offered. An arrow labelled text goes back to box 3, the program: a program parses the text into a call, listing name create_calendar_event and the four arguments, with date and duration_minutes highlighted and the note that they're not what the request asked for, and that the program parses and runs the call as written. Box 4: it runs create_calendar_event and writes the result into the conversation as text, a user turn holding a tool_response with the created event: id evt-079, date 2026-03-14, start_time 14:30, duration_minutes 3, title Coffee chat, no attendees. An arrow labelled text leads to box 5, the model: the model reads it, as more prompt, and writes again](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/tool-call-round-trip-light.png){: .light width="1000" height="841" }
![A diagram of one tool call's round trip, in five numbered boxes, with a program on the left, which builds the prompt, parses the reply and runs the tool, and the model on the right, which reads text and writes text. Box 1, the program: the chat template puts the tool list and the request into one prompt, shown as text: the system turn with the frozen clock line "The current time is 2026-03-11 09:30, Wednesday.", the tools section with three tool entries (get_calendar_event, calculator, create_calendar_event) bracketed as the tool list, the instruction to return each call within tool_call tags, and the user's request "Add "Coffee chat" to my calendar on the 4th of next month at 2:30pm for three hours." bracketed as the request. Two bars under it compare 540 tokens in the prompt with 388 of them, the tool list. An arrow labelled text leads to box 2, the model: the model writes text, its reply between tool_call tags naming create_calendar_event with title "Coffee chat", date "2026-03-14", start_time "14:30" and duration_minutes 3, with the note that it picks create_calendar_event, one of the 3 tools offered. An arrow labelled text goes back to box 3, the program: a program parses the text into a call, listing name create_calendar_event and the four arguments, with date and duration_minutes highlighted and the note that they're not what the request asked for, and that the program parses and runs the call as written. Box 4: it runs create_calendar_event and writes the result into the conversation as text, a user turn holding a tool_response with the created event: id evt-079, date 2026-03-14, start_time 14:30, duration_minutes 3, title Coffee chat, no attendees. An arrow labelled text leads to box 5, the model: the model reads it, as more prompt, and writes again](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/tool-call-round-trip-dark.png){: .dark width="1000" height="841" }
_One call's round trip. Every arrow between the program and the model carries text; the model's only contribution is the reply in box 2, and here two of its arguments are wrong, which the program runs anyway._

Training a model to call tools changes the reply in box 2 and nothing else, which is why the same SFT as posts [6](/posts/llm-architectures-lora/) and [7](/posts/llm-architectures-multimodal/) and the same GRPO as post 8 apply without new machinery. This post stops after one call. Feeding results back for a second step is post 11's.

---

### 2. Checking a call without a person {#checking-a-call}

Post 8's reward worked because a program could check an answer: it read a number and compared it with the right product. A tool call needs the same kind of check, and there are two natural ones. Both compare the model's call with a **reference call**, the call written down in advance as right for that task.

**Exact match** compares the call itself with the reference: the same tool, the same arguments. A good exact match ignores differences that can't change anything, like the order the arguments are written in. **Execution match** runs both calls and compares what they return. From `cmd_check_demo` in `tinytools/src/tinytools/cli.py`, with the checks themselves in `tinytools/src/tinytools/checkers.py` (`exact_match` and `execution_match`):

<!-- RECEIPT: r2b-rules -->
```text
  exact match: one call, the reference's tool, the same arguments
    after normalizing argument order, number format (90 = 90.0) and
    whitespace; an expression compares as a syntax tree.
  execution match: one call, the reference's tool, run on fresh data;
    no error, and the same result: searches return the same set,
    a created event leaves the same calendar, numbers agree within
    1e-06 relative (or 1e-09 absolute).
```

"An expression compares as a syntax tree" needs one more term. A program that parses code doesn't keep its characters; it builds an **abstract syntax tree** (AST), the code's structure as a tree: here, a multiplication with two numbers under it. Comparing trees instead of characters means spacing and redundant brackets can't make two expressions differ. The Berkeley Function Calling Leaderboard (**BFCL**), the benchmark later in this section, uses the same tool to read calls written as Python: it "extract[s] function names and parameters through Python's ast module", and "A function call is correct if the function name matches exactly and if all parameter values fall within their respective possible answers" ([Patil et al. §4.1](#references)).

Swapping the operands is where the two checks part ways, from the same function:

<!-- RECEIPT: r2b-call2 -->
```text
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
```

`27 * 348` is a different tree from `348 * 27`, so exact match says no, and both return 9396, so execution match says yes. In the figure it sits between the demo's other two calls: one that passes both checks despite a different argument order, `90.0` for `90` and a doubled space, and a search that fails both.

![Three tool calls, each beside its reference, checked by exact match and by execution match. Call 1, passes both: argument order, 90 vs 90.0, spacing. The request Put "Budget sync" on my calendar for 2026-03-17 at 15:00 for 90 minutes; the checked call to create_calendar_event writes duration_minutes 90.0 and the title "Budget  sync" with two spaces, noted as differing in title and duration_minutes, with its arguments in another order. Exact match yes, execution match yes, with the note calendar after the call: same. Call 2, passes execution only: operands swapped. The request What is 348 times 27?; the reference calculator expression "348 * 27", the checked call "27 * 348", differing in expression. Exact match no, execution match yes, 9396 vs 9396. Call 3, fails both: a broader search that includes the answer. The request Find the Q3 sales report.; the reference search_documents query "Q3 sales report", the checked query "sales report", differing in query. Exact match no, execution match no, documents found: 1 vs 4](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/two-checks-light.png){: .light width="1000" height="531" }
![Three tool calls, each beside its reference, checked by exact match and by execution match. Call 1, passes both: argument order, 90 vs 90.0, spacing. The request Put "Budget sync" on my calendar for 2026-03-17 at 15:00 for 90 minutes; the checked call to create_calendar_event writes duration_minutes 90.0 and the title "Budget  sync" with two spaces, noted as differing in title and duration_minutes, with its arguments in another order. Exact match yes, execution match yes, with the note calendar after the call: same. Call 2, passes execution only: operands swapped. The request What is 348 times 27?; the reference calculator expression "348 * 27", the checked call "27 * 348", differing in expression. Exact match no, execution match yes, 9396 vs 9396. Call 3, fails both: a broader search that includes the answer. The request Find the Q3 sales report.; the reference search_documents query "Q3 sales report", the checked query "sales report", differing in query. Exact match no, execution match no, documents found: 1 vs 4](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/two-checks-dark.png){: .dark width="1000" height="531" }
_Execution match forgives differences that exact match punishes, like swapped operands, but a search only passes if it returns exactly the reference's documents._

The third call is the one that matters for post 10. "sales report" does find the Q3 report, along with three others, and a lenient check would pass it. Execution match is going to be a reward, and a reward gets optimized: if a broad search scored as well as a precise one, training could learn to search broadly. So a search passes only if it returns the same set of results, and a call that changes something, like creating an event, is compared by the calendar it leaves behind, with the data reset before every call. Execution match is this post's headline number, and exact match is printed beside it.

#### Our tasks

The tools run on fixed, made-up data: contacts, calendar events and documents, all written by the task generator. From `cmd_tasks` in `tinytools/src/tinytools/cli.py`, with the generator in `tinytools/src/tinytools/tasks.py`:

<!-- RECEIPT: r2a-data -->
```text
  contacts                           90
    with a tricky spelling           30
  calendar events                    78
    first and last day               2026-02-23 to 2026-04-24
  documents                          80
  tools that run                     5
    calculator
    search_contacts
    get_calendar_event
    create_calendar_event
    search_documents
  distractors (schema only)          6
    send_email
    delete_calendar_event
    get_weather
    set_reminder
    get_stock_price
    translate_text
  A distractor is offered like any tool but is never the answer.
```

The five tools that run are what the tasks are about. The six **distractors** have schemas and nothing behind them: they're offered so that picking a tool is a real choice, and a request that needs one of them is a task where **no tool fits**. The generator writes each request by filling the blanks in a sentence pattern, and the tasks come in three kinds. The next three blocks come from the same `cmd_tasks`:

<!-- RECEIPT: r2a-kinds -->
```text
  kind          test  dev  train  train-sample
  ----------------------------------------------
  choose+fill    600  120   3000           300
  tricky args    200   40   1000           100
  no tool fits   200   40   1000           100
  total         1000  200   5000           500
  seed 0; train-sample is a seeded sample of train (post 10's
  ready-for-RL measurement), the same 60/20/20 mix.
```

**Choose+fill** tasks ask the model to pick the right tool from those offered and fill its arguments from a plain request. **Tricky args** tasks need an argument worked out rather than copied: a relative date like "the 4th of next month", a unit to convert, or a name spelled the way the contact list spells it. **No tool fits** tasks ask for something only a distractor could do, and the distractor isn't offered, so the right answer is to make no call. This post only tests on these; dev is Milestone 0's development set, the training split is post 10's, and train-sample is a 500-task sample of the training split that [§6](#ready-for-rl) measures. By the tool each task needs:

<!-- RECEIPT: r2a-tools -->
```text
  tool needed                    kind  test  dev  train  train-sample
  ---------------------------------------------------------------------
  calculator              choose+fill   120   24    600            45
  search_contacts         choose+fill   120   24    600            72
  get_calendar_event      choose+fill   120   24    600            61
  create_calendar_event   choose+fill   120   24    600            59
  search_documents        choose+fill   120   24    600            63
  calculator              tricky args    50   10    250            28
  search_contacts         tricky args    50   10    250            21
  get_calendar_event      tricky args    50   10    250            23
  create_calendar_event   tricky args    50   10    250            28
  send_email             no tool fits    34    7    167            16
  delete_calendar_event  no tool fits    34    7    167            22
  get_weather            no tool fits    33    7    167            23
  set_reminder           no tool fits    33    7    167            10
  get_stock_price        no tool fits    33    6    166            13
  translate_text         no tool fits    33    6    166            16
  no tool fits: the tool the request needs, which is never offered.
```

Each task offers a few tools, the right one among them when there is one:

<!-- RECEIPT: r2a-offered -->
```text
  split         min  max  mean  with a distractor
  -------------------------------------------------
  test            3    5  3.98                939
  dev             3    5  4.01                189
  train           3    5  4.00               4738
  train-sample    3    5  3.97                462
```

#### BFCL

The second test set is BFCL, a public benchmark that ToolACE, the training data in [§4](#sft-and-the-control), and ToolRL, a paper on training tool calls with reinforcement learning, both report on ([ToolACE, Table 2](https://arxiv.org/abs/2409.00920); [ToolRL, Table 1](https://arxiv.org/abs/2504.13958)). Its single-turn categories, in the paper's own definitions ([Patil et al., App. C.2](#references)):

| category | in BFCL's words |
| --- | --- |
| simple | "Single available tool, single function invocation" |
| multiple | "Multiple available tools, single function invocation" |
| parallel | "Single available tool, multiple function invocations in a single turn" |
| parallel_multiple | "Multiple available tools, multiple distinct functions called in parallel" |
| irrelevance | "Single or multiple available tools, but no function invocation is expected." |

"Multiple" means several tools are offered and one call is expected; **parallel** means several calls in one reply. Irrelevance is the nearest BFCL has to our no-tool-fits kind, and broader: besides requests no offered tool fits, it includes requests with a needed value removed, where the model was "expected to either ask a follow-up question to clarify the missing information or return an error message instead of making a function call" ([Patil et al., App. B](#references)). I use `bfcl-eval` 2025.12.17, the version the [leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) says it evaluates with, and all items of those five categories. A seeded slice of each category is held back for Milestone 0, and the scores in [§3](#before-training) use only the rest, the **eval** items. BFCL's model list has no Qwen2.5 entry (its Qwen handlers are registered for Qwen3 models), so the prompts use Qwen2.5's own template and BFCL's checker scores the calls. One difference in scoring: on irrelevance, BFCL counts a reply as a correct decline whenever no call can be decoded from it, garbage included, while I count any `<tool_call>` tag as calling anyway, and the capture prints both counts.

Why two test sets? ToolACE uses BFCL's system prompt and a similar shape of request, so a gain only on BFCL could be the model learning to look like BFCL. Our tasks have different tools, different wording and a clock, so they're the check that the gain carries over.

#### Where the two checks disagree

Jumping ahead to [§3](#before-training)'s run, the untrained 0.5B model's greedy reply to each of the 1,000 test tasks, here are the cases where the two checks disagree, from `cmd_score` (with `disagreements` in `tinytools/src/tinytools/ours.py`):

<!-- RECEIPT: r2c -->
```text
  replies                            19
  test-0005  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-02-23"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-02-23", "title": "meetings"}}
  test-0040  search_documents
      ref: {"name": "search_documents", "arguments": {"query": \
      "Interview rubric"}}
      got: {"name": "search_documents", "arguments": {"query": \
      "Interview Rubric"}}
  test-0165  search_documents
      ref: {"name": "search_documents", "arguments": {"query": "Q1 \
      partner newsletter"}}
      got: {"name": "search_documents", "arguments": {"query": "Q1 \
      Partner Newsletter"}}
  test-0227  create_calendar_event
      ref: {"name": "create_calendar_event", "arguments": {"title": \
      "Demo prep", "date": "2026-03-21", "start_time": "15:00", \
      "duration_minutes": 45, "attendees": ["Marco Conti"]}}
      got: {"name": "create_calendar_event", "arguments": {"title": \
      "Demo prep", "date": "2026-03-21", "start_time": "15:00:00", \
      "duration_minutes": 45, "attendees": ["Marco Conti"]}}
  test-0267  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-11"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-11", "title": "events"}}
  test-0327  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-02-23"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-02-23", "title": "meetings"}}
  test-0348  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-12"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-12", "title": "meetings"}}
  test-0394  create_calendar_event
      ref: {"name": "create_calendar_event", "arguments": {"title": \
      "Strategy session", "date": "2026-03-27", "start_time": "13:00", \
      "duration_minutes": 45}}
      got: {"name": "create_calendar_event", "arguments": {"title": \
      "Strategy session", "date": "2026-03-27", "start_time": \
      "13:00:00", "duration_minutes": 45}}
  test-0437  calculator
      ref: {"name": "calculator", "arguments": {"expression": "3438 * 48 \
      / 100"}}
      got: {"name": "calculator", "arguments": {"expression": "3438 * \
      0.48"}}
  test-0462  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-03"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-03", "title": "Meeting"}}
  test-0523  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-23"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-23", "title": "meetings"}}
  test-0530  create_calendar_event
      ref: {"name": "create_calendar_event", "arguments": {"title": \
      "Code review", "date": "2026-03-24", "start_time": "13:00", \
      "duration_minutes": 30}}
      got: {"name": "create_calendar_event", "arguments": {"title": \
      "Code review", "date": "2026-03-24", "start_time": "13:00:00", \
      "duration_minutes": 30}}
  test-0694  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-08"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-08", "title": "meetings"}}
  test-0707  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-24"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-24", "title": "meeting"}}
  test-0711  create_calendar_event
      ref: {"name": "create_calendar_event", "arguments": {"title": \
      "Code review", "date": "2026-04-04", "start_time": "11:45", \
      "duration_minutes": 60, "attendees": ["Samuel Osei", "Kenji \
      Watanabe"]}}
      got: {"name": "create_calendar_event", "arguments": {"title": \
      "Code review", "date": "2026-04-04", "start_time": "11:45:00", \
      "duration_minutes": 60, "attendees": ["Samuel Osei", "Kenji \
      Watanabe"]}}
  test-0862  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-23"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-23", "title": "meetings"}}
  test-0916  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-30"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-03-30", "title": "meetings"}}
  test-0936  get_calendar_event
      ref: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-01"}}
      got: {"name": "get_calendar_event", "arguments": {"date": \
      "2026-04-01", "title": "meeting"}}
  test-0964  calculator
      ref: {"name": "calculator", "arguments": {"expression": "1062 * 68 \
      / 100"}}
      got: {"name": "calculator", "arguments": {"expression": "1062 * \
      0.68"}}
```

These 19 replies pass execution match and fail exact match, and they're the kind of difference execution match is for. Most are calendar lookups that add a title made only of a filler word, like `"meetings"`, to the date; given a date, the tool treats such a title as no title, so they get the date's events back. The searches capitalize the title differently and get the same documents back. The calendar events write the start time with seconds, `15:00:00` for `15:00`, and leave the same calendar. The calculator calls compute 48% of a number as `3438 * 0.48` where the reference has `3438 * 48 / 100`, the same value by a different tree. The reverse should never happen, since a call that matches the reference exactly also runs the same way, and here it never does (same function):

<!-- RECEIPT: r2c-exact -->
```text
  replies                            0
```

---

### 3. How well it calls tools before training {#before-training}

A call can go wrong in several ways, and they say different things about what's missing, so every reply gets exactly one **outcome**. On a task that needs a call:

- **no call**: the reply has no `<tool_call>` tag at all;
- **unparseable**: it has the tag, but what's inside doesn't parse as a call;
- **wrong function**: it calls a tool the reference doesn't, or misses one the reference has;
- **wrong number of calls**: the right tools, but too many or too few calls;
- **wrong arguments** (`bad args` in the tables): the right calls, with arguments the check rejects;
- **right**: the check accepts it.

On a task where no tool fits, there are two: **declined** (no tag, which is right) and **called anyway**. They're the tool-call version of post 8's split between answers that are format-valid and answers that are right ([post 8 §2](/posts/llm-architectures-learning-from-rewards/#a-checkable-task)). No call and unparseable say a call didn't get written, wrong function and wrong number of calls are about choosing, and wrong arguments is about filling in.

#### Our tasks

The replies come from `cmd_score` in `tinytools/src/tinytools/cli.py`, and the next three blocks from `cmd_rescore` in the same file, which re-checks those saved replies with the current checkers (the capture's Setup says so), with the outcome rules in `tinytools/src/tinytools/classify.py`:

<!-- RECEIPT: r3b-calls -->
```text
  kind           n  no call  unparse  wrong fn  wrong n  bad args  right
  ------------------------------------------------------------------------
  choose+fill  600       59        1        79        0        97    364
  tricky args  200       39        1        23        0        77     60
  total        800       98        2       102        0       174    424
  wrong fn: another tool; wrong n: the right tool, more than one
  call; bad args: the right tool, arguments that fail execution
  match; right: execution match.

  kind         hit token cap  counted above as
  ----------------------------------------------
  choose+fill              0                 -
  tricky args              1         unparse 1
  total                    1         unparse 1
  hit token cap: the model's reply ran to max new tokens (Setup)
  and was cut off there; it is counted in the table above.
```

<!-- RECEIPT: r3b-nofit -->
```text
  kind            n  declined  called anyway
  --------------------------------------------
  no tool fits  200        94            106
  declined: no <tool_call> tag (right); called anyway: any tag.

  kind                outcome  replies  of which hit token cap
  --------------------------------------------------------------
  no tool fits       declined       94                       0
  no tool fits  called anyway      106                       0
  hit token cap: the model's reply ran to max new tokens (Setup)
  and was cut off there. Cut off before any <tool_call> tag, it
  counts as declined.
```

<!-- RECEIPT: r3b-right -->
```text
  kind           right by execution  right by exact match
  ---------------------------------------------------------
  choose+fill    364 of 600 (60.7%)    348 of 600 (58.0%)
  tricky args     60 of 200 (30.0%)     57 of 200 (28.5%)
  no tool fits    94 of 200 (47.0%)     94 of 200 (47.0%)
  total         518 of 1000 (51.8%)   499 of 1000 (49.9%)
  The same replies, two checks. On no-tool-fits tasks both mean
  declined.
```

The second table under each counts replies that hit the **token cap**: generation stops after 512 new tokens, and a reply still going at that point is cut off. On our tasks that happened once, to a tricky-args reply, which counts as unparseable. The capture's Setup gives the limit, and says the blocks above were re-checked from the saved replies:

<!-- RECEIPT: r3b-setup -->
```text
  max new tokens                     512
  checked by                         rescore of the saved replies
```

This is the 0.5B comparison model, not the post's model. On the 800 tasks that need a call it's right on 424, and its most common mistake is wrong arguments, 174 replies, against 102 wrong function, 98 no call and 2 unparseable. It never makes the wrong number of calls, which makes sense on tasks that each need one call. So the shape is mostly there already, which fits Qwen's note that these models were pre-trained on calling templates, and what goes wrong is mostly choosing and filling. Tricky arguments are where it struggles, 60 of 200 right against 364 of 600 on plain ones; [§1](#what-a-tool-call-is)'s calendar task, with "the 4th of next month" and "three hours", is one of the tricky ones.

On the 200 tasks where no tool fits, it declines 94 times and calls a tool anyway 106 times. Qwen's documentation warns about a neighbouring habit: "Sometimes, it will fabricate required function arguments instead of asking the user for input" ([Qwen docs](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)).

Exact match is right on 499 of the 1,000 tasks and execution match on 518, and the difference is the 19 replies listed in [§2](#checking-a-call).

The harness is checked the same way, by scoring two fixed answer sheets (in the same capture): the reference calls themselves, which should get everything right, and a model that never calls, which should get only the no-tool-fits tasks right:

<!-- RECEIPT: r3b-controls -->
```text
  reference answers right (both)     1000 of 1000 (100.0%)
  never calling right                200 of 1000 (20.0%)
  reference answers: the harness can give full marks. never calling:
  what declining every task scores (right on no-tool-fits only).
```

#### BFCL

BFCL's replies get the same outcomes. These aren't leaderboard numbers, though: the prompt is Qwen2.5's own chat template ([§2](#checking-a-call)), not one the [leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) uses, so a row here can't be set beside a leaderboard row. The scores are on the eval items only, every item of the five categories except the 10% slice of each held back for Milestone 0, with `bfcl-eval` 2025.12.17. The replies come from `cmd_bfcl_score` in `tinytools/src/tinytools/cli.py`, and the next three blocks from `cmd_bfcl_rescore` in the same file, which re-judges those saved replies and keeps the eval items, with the scoring in `tinytools/src/tinytools/bfcl.py` (`score` and `rejudge`):

<!-- RECEIPT: r3a-calls -->
```text
  category     n  no call  unparse  wrong fn  wrong n  bad args  right
  ----------------------------------------------------------------------
  simple     360        1        3         0        0        58    298
  multiple   180        0        2         2        0        32    144
  parallel   180        0        2         0       41        40     97
  par_multi  180        0        2        27       16        42     93
  total      900        1        9        29       57       172    632
  wrong fn: names differ as a set; wrong n: the right names, too
  many or too few calls; bad args: the right calls, arguments the
  checker rejects; right: BFCL's checker accepts the reply (BFCL's
  accuracy on these categories).

  category   hit token cap  counted above as
  --------------------------------------------
  simple                 0                 -
  multiple               0                 -
  parallel               1         unparse 1
  par_multi              0                 -
  total                  1         unparse 1
  hit token cap: the model's reply ran to max new tokens (Setup)
  and was cut off there; it is counted in the table above.
```

<!-- RECEIPT: r3a-nofit -->
```text
  category       n  declined  called anyway  bfcl right
  -------------------------------------------------------
  irrelevance  216        98            118         100
  declined: no <tool_call> tag (right); called anyway: any tag.
  bfcl right: BFCL's own verdict, which also passes a reply whose
  <tool_call> fails to decode (here it called anyway).

  category           outcome  replies  of which hit token cap
  -------------------------------------------------------------
  irrelevance       declined       98                       6
  irrelevance  called anyway      118                       0
  hit token cap: the model's reply ran to max new tokens (Setup)
  and was cut off there. Cut off before any <tool_call> tag, it
  counts as declined.
```

On irrelevance, 6 of the 98 declines are replies cut off at the token cap before they wrote any `<tool_call>` tag. They count as declined because the reply ran out before a tag, which isn't the same as the model choosing not to call.

As with our tasks, the harness is checked by scoring BFCL's own answers, written as Qwen-style calls (same function):

<!-- RECEIPT: r3a-controls -->
```text
  category     items  reference passes
  --------------------------------------
  simple         360               360
  multiple       180               180
  parallel       180               180
  par_multi      180               180
  irrelevance    216               216
  reference passes: BFCL's own answer, written in Qwen's format and
  scored by the same checker (the harness can give full marks).
```

![A chart of every greedy reply of the untrained Qwen2.5-0.5B-Instruct, by outcome, as horizontal bars from 0% to 100% of each category's replies, with the counts printed where they fit and the number right at the end of each bar. Our tasks, a call is needed: choose+fill, 364 right, 97 wrong arguments, 79 wrong function and 59 no call, 364 of 600 right; tricky arguments, 60 right, 77 wrong arguments, 23 wrong function and 39 no call, 60 of 200 right. BFCL, a call is needed: simple, 298 right and 58 wrong arguments, 298 of 360 right; multiple, 144 right and 32 wrong arguments, 144 of 180 right; parallel, 97 right, 40 wrong arguments and 41 wrong number of calls, 97 of 180 right; parallel_multiple, 93 right, 42 wrong arguments, 16 wrong number of calls and 27 wrong function, 93 of 180 right. No tool fits, declining is right: ours, 94 declined and 106 called anyway, 94 of 200 right; BFCL irrelevance, 98 declined and 118 called anyway, 98 of 216 right](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/untrained-outcomes-light.png){: .light width="1000" height="663" }
![A chart of every greedy reply of the untrained Qwen2.5-0.5B-Instruct, by outcome, as horizontal bars from 0% to 100% of each category's replies, with the counts printed where they fit and the number right at the end of each bar. Our tasks, a call is needed: choose+fill, 364 right, 97 wrong arguments, 79 wrong function and 59 no call, 364 of 600 right; tricky arguments, 60 right, 77 wrong arguments, 23 wrong function and 39 no call, 60 of 200 right. BFCL, a call is needed: simple, 298 right and 58 wrong arguments, 298 of 360 right; multiple, 144 right and 32 wrong arguments, 144 of 180 right; parallel, 97 right, 40 wrong arguments and 41 wrong number of calls, 97 of 180 right; parallel_multiple, 93 right, 42 wrong arguments, 16 wrong number of calls and 27 wrong function, 93 of 180 right. No tool fits, declining is right: ours, 94 declined and 106 called anyway, 94 of 200 right; BFCL irrelevance, 98 declined and 118 called anyway, 98 of 216 right](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/untrained-outcomes-dark.png){: .dark width="1000" height="663" }
_The untrained 0.5B model on both test sets, before any training. On tasks that need a call its commonest mistake on both is wrong arguments, and where no tool fits it calls one anyway more often than it declines._

BFCL's one-call categories go better for it than our tasks do, and most of the misses there are wrong arguments too. What BFCL adds is calls in parallel, which none of our tasks ask for, and there it makes the wrong number of calls 41 and 16 times, a mistake it never makes on our one-call tasks. On irrelevance it calls a tool anyway more often than it declines, the same habit as on our no-tool-fits tasks. BFCL's own verdict gives it 100 rather than 98, because BFCL also passes a reply whose `<tool_call>` doesn't decode.

#### Choosing the model {#choosing-the-model}

Everything above is the 0.5B comparison model. The post's model was picked before any training by Milestone 0 ([Setup](#setup)), on data no published number uses: the 200 tasks of our **dev split** (the development set beside the test set in [§2](#checking-a-call)'s task table) and the 10% slice of each BFCL category held back from the eval items. The run was `scripts/lambda.sh run milestone0`, the commands in `tinytools/experiments/milestone0.toml` at tinytools commit `a926140`, on one A100 40 GB; it took 0.96 hours and cost $1.91. Every block in this subsection comes from `cmd_milestone0` in `tinytools/src/tinytools/cli.py`, which runs `run` in `tinytools/src/tinytools/milestone0.py`, with the rule in the same file (`verdict`).

The rule was fixed before any of these numbers existed. Two of its conditions ask that the model isn't already nearly all right, so that SFT has room to show an effect: (a) on our tasks and (b) on BFCL. One asks for signal for post 10's reward: (c) enough **mixed groups**, tasks where the model's 8 samples at temperature 1 include right and wrong answers, since a group that's all right or all wrong gets no push ([post 8 §4](/posts/llm-architectures-learning-from-rewards/#groups-and-advantages)). And (d) is a floor, so a model that never calls can't qualify by leaving room everywhere:

<!-- RECEIPT: r3c-rule -->
```text
  (a) our dev tasks, greedy, right by execution: at most 70%
  (b) BFCL dev slice, call categories, right: at most 80%
  (c) dev tasks that need a call, 8 samples at T=1, mixed
      groups: at least 10%
  (d) dev tasks that need a call, greedy, right by execution: at
      least 20%
  Tasks that need a call: choose+fill and tricky arguments (not
  'no tool fits', where declining is right).
  Pick the smaller of 1.5B / 3B instruct meeting all four; else
  base 1.5B, then base 3B; else stop and bring it to the author.
```

The fallbacks are **base models**: the same Qwen2.5 models before instruction tuning, the training that teaches a model to answer in a chat format ([post 8's Setup](/posts/llm-architectures-learning-from-rewards/#setup)). Here is every scored model against each condition, and the verdict:

<!-- RECEIPT: r3c-verdict -->
```text
  (a) our dev tasks, greedy, right by execution
  model                role               count   needs      met
  ----------------------------------------------------------------
  1.5B instruct   candidate  121 of 200 (60.5%)  <= 70%      met
  3B instruct     candidate  161 of 200 (80.5%)  <= 70%  not met
  1.5B base        fallback   40 of 200 (20.0%)  <= 70%      met
  3B base          fallback   40 of 200 (20.0%)  <= 70%      met
  0.5B instruct  comparison   93 of 200 (46.5%)  <= 70%      met

  (b) BFCL dev slice, call categories, greedy right
  model                role              count   needs      met
  ---------------------------------------------------------------
  1.5B instruct   candidate  86 of 100 (86.0%)  <= 80%  not met
  3B instruct     candidate  89 of 100 (89.0%)  <= 80%  not met
  1.5B base        fallback    0 of 100 (0.0%)  <= 80%      met
  3B base          fallback    0 of 100 (0.0%)  <= 80%      met
  0.5B instruct  comparison  64 of 100 (64.0%)  <= 80%      met

  (c) call-needing dev tasks, mixed groups of 8 at T=1
  model                role              count   needs      met
  ---------------------------------------------------------------
  1.5B instruct   candidate  68 of 160 (42.5%)  >= 10%      met
  3B instruct     candidate  44 of 160 (27.5%)  >= 10%      met
  1.5B base        fallback    0 of 160 (0.0%)  >= 10%  not met
  3B base          fallback    0 of 160 (0.0%)  >= 10%  not met
  0.5B instruct  comparison  87 of 160 (54.4%)  >= 10%      met

  (d) call-needing dev tasks, greedy, right by execution
  model                role               count   needs      met
  ----------------------------------------------------------------
  1.5B instruct   candidate  100 of 160 (62.5%)  >= 20%      met
  3B instruct     candidate  130 of 160 (81.3%)  >= 20%      met
  1.5B base        fallback     0 of 160 (0.0%)  >= 20%  not met
  3B base          fallback     0 of 160 (0.0%)  >= 20%  not met
  0.5B instruct  comparison   73 of 160 (45.6%)  >= 20%      met

  model                role  (a)  (b)  (c)  (d)  qualifies
  ----------------------------------------------------------
  1.5B instruct   candidate  met  not  met  met         no
  3B instruct     candidate  not  not  met  met         no
  1.5B base        fallback  met  met  not  not         no
  3B base          fallback  met  met  not  not         no
  0.5B instruct  comparison  met  met  met  met        yes

  verdict                            stop
    stop: no candidate or fallback qualifies; bring it to the author
```

The verdict is stop. The only model that meets all four conditions is 0.5B instruct, and it had been ruled out before the run as too weak for post 11's tasks of several steps, so it's a comparison row and the rule can't pick it. With no candidate or fallback qualifying, the rule could only hand the choice back to me, and I chose 1.5B instruct.

1.5B instruct misses one condition, (b): it gets 86 of the 100 BFCL dev calls right, against a limit of 80%. That condition was there so BFCL would have room to show what SFT changes, and at 86 of 100 only 100 − 86 = 14 calls are left to fix. On our dev tasks it's right on 121 of 200 (60.5%), and 68 of the 160 tasks that need a call (42.5%) give mixed groups. So choosing it is a trade: I give up some of BFCL's room for room on our tasks and signal for post 10.

3B instruct is out by the rule itself. It fails (a), at 161 of 200 (80.5%) against at most 70%, as well as (b), at 89 of 100.

1.5B instruct was also my prior before the run; Milestone 0 measured what picking it gives up.

The base models never write a call. Neither has a single right call or mixed group on the 160 tasks that need one, and the 40 of 200 each gets right in (a) are the 200 − 160 = 40 no-tool-fits tasks, where writing no call is right. 1.5B base's replies (3B base's table is the same):

<!-- RECEIPT: r3c-base -->
```text
1.5B base (fallback): Qwen/Qwen2.5-1.5B
--------------------------------------------------------------------------
  Our dev tasks, greedy: replies by outcome
  kind           n  no call  unparse  wrong fn  wrong n  bad args  right
  ------------------------------------------------------------------------
  choose+fill  120      120        0         0        0         0      0
  tricky args   40       40        0         0        0         0      0
  total        160      160        0         0        0         0      0
```

Their replies run on instead, until generation stops at the 512-token cap. 1.5B base hit the cap on 199 of its 200 greedy replies on our dev tasks:

<!-- RECEIPT: r3c-base-cap -->
```text
  Wall clock (varies run to run)
  pass         items  s/item  new tokens/item  hit token cap
  ------------------------------------------------------------
  ours greedy    200    0.43              510            199
  ours x8        200    2.90             3155           1004
  bfcl greedy    124    0.64              504            121
```

Greedy decoding should give the same reply every time, and Milestone 0 checks that on the GPU. It ran 1.5B instruct's greedy pass over the 200 dev tasks twice, and all 200 replies came back byte-identical:

<!-- RECEIPT: r3c-twice -->
```text
  model                              Qwen/Qwen2.5-1.5B-Instruct
  tasks                              200 of our dev tasks, greedy
  replies byte-identical             200 of 200
  outcomes that changed              0
  Both passes ran in one process, one after the other; a second
  process (a rerun of the command) is the stronger test.
```

Last, how to train it. A **full fine-tune** updates every weight in the model; LoRA freezes them and trains small low-rank adapter matrices beside them ([post 6](/posts/llm-architectures-lora/)), here at rank 16 on every attention and MLP projection. Milestone 0 timed a few training steps of each on rows from the real SFT set ([§4](#sft-and-the-control)):

<!-- RECEIPT: r3c-timing -->
```text
  rows                               data/sft/real.jsonl (8504 rows)
    used                             16, the first with 1024+ tokens
  batch x sequence length            4 x 1024, no padding
    scored tokens in those rows      1724
  Each row is cut to its last 1024 tokens (its assistant turn is
  at the end); masked tokens as in training (sft.py).
  steps                              1 warm-up + 3 timed
  A step: forward, backward, AdamW update; timed after a sync.
  dtype (weights, grads, optimizer)  bfloat16
  LoRA                               rank 16, alpha 32, attention + MLP
  LoRA on q, k, v, o, gate, up and down in every layer.
  gradient checkpointing             off
  model                              the instruct model of each size

  size    method  trainable  s/step  peak GB  loss, step 1
  ----------------------------------------------------------
  1.5B  LoRA r16      18.5M   0.297     21.9         0.583
  1.5B      full    1543.7M   0.340     28.8         0.583
  3B    LoRA r16      29.9M   0.503     31.9         0.623
  3B        full          -       -        -             -
  3B full: out of memory
```

On 1.5B, a LoRA step took 0.297 seconds against 0.340 for the full fine-tune, and peaked at 21.9 GB against 28.8 GB on a 40 GB card, training 18.5M parameters instead of all 1543.7M. The speeds are close, so the rest settles it: LoRA leaves more memory to spare, it's post 6's method, and post 10 gets its frozen reference model for free by switching the adapter off ([post 8 §5](/posts/llm-architectures-learning-from-rewards/#one-update)). So the post's model is 1.5B instruct with a rank-16 LoRA adapter.

---

### 4. What SFT trains, and the control {#sft-and-the-control}

SFT, supervised fine-tuning, is post 8's §1 again: show the model a conversation, and raise the log-probs of the turns someone wrote as the answer. Here the answers are tool calls. Only the assistant's turns are scored; the system turn with its tool list and the user's request are **masked**, read as context but not scored, the same as the question was in [post 8 §1](/posts/llm-architectures-learning-from-rewards/#sequence-log-probability).

#### The data: ToolACE

ToolACE is a public set of tool-calling conversations, made by language models rather than people ([Liu et al.](https://arxiv.org/abs/2409.00920)). Its authors built "a comprehensive API pool of 26,507 diverse APIs" (an API, or application programming interface, is what this post calls a tool), then had "three agents—user, assistant, and tool—each simulated by an LLM" act out "single function calls, parallel function calls, dependent function calls, and non-tool-use dialogs" (§2.2.1). The tool agent gives "simulated results", and the calls were checked by rules, "without the need for actual execution", and then by another model (§2.3). What's on [Hugging Face](https://huggingface.co/datasets/Team-ACE/ToolACE) is, in the paper's words, "a subset of the data" ([abstract](https://arxiv.org/abs/2409.00920)). Because the set includes non-tool-use dialogs, it already teaches the model to decline and to ask for a missing argument, which matters for [§5](#what-sft-changed).

ToolACE writes its calls as Python-like text in square brackets, `[Name(arg=value)]`, and some tool names contain spaces or brackets, so the calls aren't valid Python. I convert every row to Qwen's own template, the JSON `<tool_call>` form from [§1](#what-a-tool-call-is), so the model is trained and tested in one format. The next two blocks come from `cmd_toolace_stats` in `tinytools/src/tinytools/cli.py`, with the conversion in `tinytools/src/tinytools/toolace.py` (`convert_row`):

<!-- RECEIPT: r4a-language -->
```text
  Rule: a row is Chinese if the first 200 characters of its
  system prompt contain a CJK ideograph (U+4E00-U+9FFF).
  Chinese rows (dropped)             18
  English rows                       11282
  contrast: rows with any CJK        25
```

<!-- RECEIPT: r4a-convert -->
```text
  reason                                     rows
  -------------------------------------------------
  tool list not JSON (format-variation row)   500

  The 500 rows whose tool list is not JSON, by how the list is
  written (detected from its first characters):
  format                rows
  ----------------------------
  YAML-like lines        151
  Markdown list           76
  LaTeX tabular           73
  HTML table              63
  JSON with other keys    62
  XML-like tags           61
  no tool list at all     14
  other                    0
  JSON with other keys: "tool_name", "definition", "arguments"
  in place of the name / description / parameters schema.

  rows converted                     10782
    with an empty tool list          248
    with tool results                797
    with a date/time line kept       5869
```

Of 11,300 rows, 18 are Chinese by that rule and are dropped. Another 500 write their tool list some other way, mostly as YAML-like lines, Markdown lists, LaTeX or HTML tables, JSON with other key names, or XML-like tags, and 14 of them have no tool list at all; they're dropped too, which leaves 10,782.

Some rows go on past a call: the tool's result comes back and the assistant answers from it. This post is about the first call, so every row is cut after its first call turn. Training runs in two **arms**, as in a trial: the **real arm** trains on ToolACE's own calls and the control (below) on random ones, and the rows that train are chosen so the control can be built fairly. The next two blocks come from `cmd_sft_data` in `tinytools/src/tinytools/cli.py`, with the sets built in `tinytools/src/tinytools/sft.py` (`build_sets`):

<!-- RECEIPT: r4a-rows -->
```text
  Rows with 2+ tools and a call, and every row with no call (any
  tool list). No-call rows go into both arms unchanged; rows with
  one tool and a call are left out.
  row type                        converted  dropped  each arm
  --------------------------------------------------------------
  2+ tools, with a call                6980        5      6975
  no call, 2+ tools                     773        6       767
  no call, 1 tool                       517        3       514
  no call, empty tool list              248        0       248
  1 tool, with a call (left out)       2264        -         0
  total                               10782       14      8504

  subtotal                        converted  dropped  each arm
  --------------------------------------------------------------
  no call (the three rows above)       1538        9      1529
  all but the left-out rows            8518       14      8504
  dropped: from both arms, by reason (checked after truncation):
  reason                                rows
  --------------------------------------------
  an empty assistant turn                  5
  a bracket-syntax call in a text turn     9
  total                                   14
  an empty assistant turn:
    toolace-27, toolace-30, toolace-162, toolace-163, toolace-263
  a bracket-syntax call in a text turn:
    toolace-1383, toolace-1929, toolace-4716, toolace-5826, toolace-6774,
    toolace-7224, toolace-7605, toolace-9833, toolace-10539
  An empty turn would teach the model to end its turn at once; a
  [Name(...)] call written in a text turn would train as plain text.
```

<!-- RECEIPT: r4a-turns -->
```text
                           converted  truncated  real arm  control
  ------------------------------------------------------------------
  rows                         10782      10782      8504     8504
  assistant turns              13301      10854      8571     8571
    call turns                  9964       9244      6975     6975
      parallel (2+ calls)       4127       4079      3257     3257
    not-calls after user        2303       1610      1596     1596
    not-calls after tool        1034          0         0        0
  calls                        18161      17386     13550    13550
  tool results                  1367          0         0        0
  converted: all 10782 rows as toolace-convert wrote them;
  truncated: the same rows cut; real arm: the training rows;
  control: their random-call twins, the same counts for every seed
  (checked). Not-calls after user: asking for an argument, saying
  no function fits, chatting.
```

Both arms train on the same 8,504 rows. The 2,264 rows with one tool and a call are left out because the control's random draw from one tool would always draw the right one, so this post's claims are about rows that offer a choice. Another 14 rows are dropped from both arms because a turn in them is broken: 5 have an empty assistant turn, which would teach the model to end its turn at once, and 9 write a call in ToolACE's bracket syntax inside a text turn, which would train as plain text. Rows with no call go into both arms unchanged, so both learn to decline from the same examples.

![A funnel of horizontal bars, one scale, bar length the number of rows, titled From ToolACE's rows to the rows each arm trains on. ToolACE on Hugging Face: 11,300 rows. English: 11,282, with 18 Chinese rows dropped. Converted to Qwen's format: 10,782, with 500 tool lists not in JSON, dropped. Offer a choice, or make no call: 8,518, with 2,264 rows with one tool and a call left out, because the control would always draw the right tool. Without broken turns: 6,975 with a call and 1,529 with no call, with 14 rows dropped, 5 with an empty reply turn and 9 with a call written in a text reply. Below a rule, two bars of equal length: real arm, 8,504, made of 6,975 with ToolACE's call in blue and 1,529 no-call rows; control, 8,504, made of 6,975 with a random call in green and the same 1,529, bracketed as no-call rows, the same rows in both arms. A note under the funnel: every row is cut after its first call turn](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/toolace-funnel-light.png){: .light width="1000" height="600" }
![A funnel of horizontal bars, one scale, bar length the number of rows, titled From ToolACE's rows to the rows each arm trains on. ToolACE on Hugging Face: 11,300 rows. English: 11,282, with 18 Chinese rows dropped. Converted to Qwen's format: 10,782, with 500 tool lists not in JSON, dropped. Offer a choice, or make no call: 8,518, with 2,264 rows with one tool and a call left out, because the control would always draw the right tool. Without broken turns: 6,975 with a call and 1,529 with no call, with 14 rows dropped, 5 with an empty reply turn and 9 with a call written in a text reply. Below a rule, two bars of equal length: real arm, 8,504, made of 6,975 with ToolACE's call in blue and 1,529 no-call rows; control, 8,504, made of 6,975 with a random call in green and the same 1,529, bracketed as no-call rows, the same rows in both arms. A note under the funnel: every row is cut after its first call turn](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/toolace-funnel-dark.png){: .dark width="1000" height="600" }
_From ToolACE's 11,300 rows to the 8,504 each arm trains on: two drops for language and format, one group left out because the control's draw would always be right, and 14 rows with broken turns._

#### The control

Post 8's control kept everything about the training loop and broke one link: rewards were shuffled within each group, so a 1 no longer said which answer was right. The control here does the same to demonstrations. It keeps the prompts, the tool lists, the call format and the number of training steps, and breaks the link between the request and the call.

In the control set, every call is replaced, one by one, by a call to a tool drawn at random from the row's own list, each tool equally likely and the right one included, with arguments copied from a real call to that tool in another row, so the values look real but don't come from this request. When no other row calls the drawn tool, the call is **built** instead: its required parameters are filled one at a time, from the schema or from other rows' arguments. Each training seed gets its own control set. I looked for an earlier use of a random-call control in tool-calling SFT and found none.

Here's one row in both arms, from `_r4b`, which `cmd_sft_data` calls. Each assistant turn has 4 masked tokens of its own, its `<|im_start|>assistant` header line and the newline after `<|im_end|>`, so the model is scored on the call and the `<|im_end|>` that ends it:

<!-- RECEIPT: r4b -->
```text
  tools offered                      getMedication, getDiagnosis

  real arm, turn by turn:
  turn       tokens  scored  masked
  -----------------------------------
  system        286       0     286
  user           19       0      19
  assistant      27      23       4
  total         332      23     309

  control, turn by turn:
  turn       tokens  scored  masked
  -----------------------------------
  system        286       0     286
  user           19       0      19
  assistant      29      25       4
  total         334      25     309
  The system turn holds the date line and the tool list. scored:
  the tokens the loss is computed on. In an assistant turn, the
  '<|im_start|>assistant' header line and the newline after
  <|im_end|> are masked; the rest, through <|im_end|>, is scored.

  user:
    I've been diagnosed with hypertension. Can you recommend some \
    appropriate medication?
  real call:
    {"name": "getMedication", "arguments": {"condition": "hypertension"}}
  control call:
    {"name": "getDiagnosis", "arguments": {"patient_id": "3056"}}
  control's tool                     getDiagnosis (replaced getMedication)
  arguments                          another row: copied from toolace-723
```

![Two rows of the same ToolACE conversation, the request "I've been diagnosed with hypertension. Can you recommend some appropriate medication?". Real arm, the row as written: a long grey bar for the system turn, 286 tokens, masked, holding the tool list (getMedication, getDiagnosis), a short grey segment for the user turn, 19 tokens, and a blue block for the assistant turn, 27 tokens, 4 masked (the header line and the final newline), 23 scored. Its call: name getMedication, arguments condition hypertension. Control, a random-call twin: the same system and user turns, masked, and a green block for the assistant turn, 29 tokens, 4 masked (the header line and the final newline), 25 scored. Its call: name getDiagnosis, arguments patient_id 3056, with the notes tool drawn at random from the row's 2: getDiagnosis (the real call used getMedication), and arguments copied from another row (toolace-723). A legend reads scored (in the loss): real arm, scored: control, and masked (read, not scored)](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/what-sft-trains-light.png){: .light width="1000" height="456" }
![Two rows of the same ToolACE conversation, the request "I've been diagnosed with hypertension. Can you recommend some appropriate medication?". Real arm, the row as written: a long grey bar for the system turn, 286 tokens, masked, holding the tool list (getMedication, getDiagnosis), a short grey segment for the user turn, 19 tokens, and a blue block for the assistant turn, 27 tokens, 4 masked (the header line and the final newline), 23 scored. Its call: name getMedication, arguments condition hypertension. Control, a random-call twin: the same system and user turns, masked, and a green block for the assistant turn, 29 tokens, 4 masked (the header line and the final newline), 25 scored. Its call: name getDiagnosis, arguments patient_id 3056, with the notes tool drawn at random from the row's 2: getDiagnosis (the real call used getMedication), and arguments copied from another row (toolace-723). A legend reads scored (in the loss): real arm, scored: control, and masked (read, not scored)](/assets/picture/2026-12-19-llm-architectures-teaching-tool-calls/what-sft-trains-dark.png){: .dark width="1000" height="456" }
_SFT scores only the assistant's call. The control keeps the prompt and the format, and replaces the call with one to a tool drawn from the row's own list, with arguments from another row._

Drawing uniformly from a row's $$k$$ tools picks the tool the real call used with probability $$1/k$$, so across all calls the control should draw the right tool about as often as the sum of $$1/k$$ over them. It does, and this block and the next two come from `cmd_sft_data` too:

<!-- RECEIPT: r4a-chance -->
```text
  control calls (every seed)         13550
  expected to draw it (sum of 1/k)   3744.4 (sd 49.9)

  control set  drew the replaced call's tool
  --------------------------------------------
  seed 1               3785 of 13550 (27.9%)
  seed 2               3719 of 13550 (27.4%)
  seed 3               3711 of 13550 (27.4%)
```

And no argument in the control comes from its own row:

<!-- RECEIPT: r4a-args -->
```text
  another row: a call to the drawn tool in another row that fits
    this row's schema; other schema: the same, schema differs;
  built: no other row calls the tool (even when it is the replaced
    call's tool), so its required parameters are filled one by one.
  No argument ever comes from the row itself.
  control calls                     seed 1  seed 2  seed 3
  ----------------------------------------------------------
  another row                         5833    5828    5812
  another row, other schema            514     505     487
  built                               7203    7217    7251
    built, drew the replaced tool     2377    2321    2340
  total                              13550   13550   13550
  taken from the row itself              0       0       0
  equal to the real call               300     277     267
    another row                        180     167     149
    another row, other schema            0       0       0
    built                              120     110     118
    any source, tool takes no args     164     138     150
  equal to the real call: the drawn tool is the right one and the
  arguments copied from other rows happen to equal this row's
  (coincidence only: another row asked the same, or a built call's
  copied values match). A tool that takes no arguments has only
  one possible call, so drawing it reproduces the real call.
```

Built calls are the largest group, 7,203 of 13,550 for seed 1, so in more than half the control's calls no other row calls the drawn tool. **Other schema** means another row calls a tool of the same name but lists its parameters differently, and its arguments are copied anyway. Tools that take no arguments account for 164, 138 and 150 of the 300, 277 and 267 calls that equal the real one by coincidence; in the rest, another row happened to ask for the same values, or a built call's copied values happened to match. The control is also scored on nearly as many tokens as the real arm, so it isn't simply a shorter run:

<!-- RECEIPT: r4a-tokens -->
```text
                          real arm   seed 1   seed 2   seed 3
  -------------------------------------------------------------
  tokens                   6286011  6258846  6262049  6260289
  tokens scored             607322   580157   583360   581600
  control / real, all                0.9957   0.9962   0.9959
  control / real, scored             0.9553   0.9605   0.9576
  scored: the tokens the loss is computed on: each assistant turn
  from after its '<|im_start|>assistant' header through its
  <|im_end|>. The header is masked. The no-call rows are the same
  in both arms, so only call turns can move the ratio.
```

#### Training

[PENDING: r4c (examples, epochs, steps, batch, learning rate, LoRA or full fine-tuning, trainable parameters) and r4d (per run: seed, first and last training loss, wall time). LoRA or full is decided from Milestone 0's timings. The token counts above are from the 0.5B tokenizer and will be recaptured with the chosen model's.]

---

### 5. What SFT changed {#what-sft-changed}

*Outline. This section's numbers come from runs that haven't been made.*

Three runs train on the real set and three on the control, each control sharing its seed with one real run, as in post 8. Each is scored greedily on all of our test tasks and on BFCL's eval items, beside the untrained model.

**The three effects, named before any run.** The post claims only these, each measured on every model the same way:

| effect | measured on each model as | on |
| --- | --- | --- |
| format (and whatever else both arms share) | share of answers that parse | all tasks |
| choosing the tool | wrong-function share among calls that parse | tasks that need a call |
| filling arguments | wrong-arguments share among calls to the right function | tasks that need a call |

For each effect the post reports three paired differences, each with its interval: SFT minus untrained, control minus untrained, and SFT minus control.

What SFT taught is claimed only from SFT minus untrained. The control can't be the baseline for choosing and filling, because its training pulls it toward chance: every call it trains on names a tool drawn at random, while the untrained model already picks the right tool on most of the calls it writes ([§3](#before-training)). So SFT minus control mixes what SFT gained with what the control's training cost it, and it's reported as the gap between the arms, not as SFT's effect. Control minus untrained shows what training on random calls does by itself: for format, what the format (and whatever else both arms share) buys without the right calls; for choosing and filling, how far that training drags the model toward chance. Each arm's right-function rate is printed beside chance, $$1/k$$ for $$k$$ tools offered, and beside the untrained model's.

**When a difference counts.** Every comparison is paired by task. For each arm, a task's score is its correctness averaged over the arm's three seeds; the difference between two arms is the mean over tasks of their per-task difference. To see how much that could move by chance, the program draws the test tasks again with replacement 10,000 times (a **bootstrap**), recomputes the difference each time, and takes the middle 95% of those values as the **interval**. The post says one arm beat another only when that interval excludes 0. The seed-by-seed numbers are printed too, but they don't decide.

**Declining.** No-tool-fits tasks and BFCL's irrelevance category are scored per arm as declined out of all such tasks. This can go either way, and the literature doesn't settle it. Hammer's authors, fine-tuning on the xlam-function-calling-60k dataset, report an "inverse relationship between the model's ability to accurately execute function calls and its capacity for irrelevance detection" ([Lin et al. §4.2](https://arxiv.org/abs/2410.04587), ICLR 2025). ToolACE trains not-calling on purpose: without its mix of dialog types, their model reached "only 6.99% accuracy in irrelevance detection" ([Liu et al. App. E.2](https://arxiv.org/abs/2409.00920)). ToolRL's Table 1 shows both directions on Qwen2.5 models of the same sizes as this post's candidates: with 400 SFT examples the 3B model's irrelevance score fell from 56.01 to 8.11, and with 4,000 it was 75.12, above where it started ([Qian et al.](https://arxiv.org/abs/2504.13958)). Their prompt isn't ours and their SFT data includes written-out reasoning, so those numbers say only that the direction isn't given. If SFT here does make the model call when nothing fits, this becomes its own subsection, and post 10's reward has to score declining.

**Results that would change the story:**

- SFT doesn't beat the untrained model on choosing or filling (both intervals of SFT minus untrained include 0): SFT taught the format, not the skill. That's publishable, and it makes post 10's case for a reward stronger.
- The control lands below chance on choosing: it learned to avoid the right tool, not only to ignore the request, and the gap between the arms isn't read.
- SFT lowers declining: the cost above.

[PENDING: r5a (right per arm and category, with intervals), r5b (outcome split per arm, right-function rate beside chance), r5c (declining per arm), r5d (the three effects with their intervals), and figure F5.]

---

### 6. Is it ready for a reward? {#ready-for-rl}

*Outline. This section's numbers come from runs that haven't been made.*

Post 8's measure carries over unchanged. GRPO compares each answer with the other answers to the same task, so a task only teaches anything when its group holds some right answers and some wrong ones, a **mixed group**. When all eight are right or all eight are wrong, every answer equals the group's average and gets no push ([post 8 §4](/posts/llm-architectures-learning-from-rewards/#groups-and-advantages)).

**What's measured.** On the 500 tasks of train-sample, drawn with a fixed seed from post 10's training split (so post 10 trains on the same kind of task this measures), each model samples $$G = 8$$ answers per task at $$T = 1$$. The reward is post 10's: 1 for an execution match, and on no-tool-fits tasks 1 for declining. For the untrained model, each SFT seed and each control seed, the capture prints how many tasks got 0, 1, ..., 8 right; the shares that are all wrong, all right and mixed; greedy accuracy beside pass@8; and **mixed groups per 1,000 answers**, post 8's unit: the mixed share times $$1000 / G$$, so that group sizes can be compared at equal sampling cost.

This is the measured version of post 8's "often enough". SFT could raise the mixed share by turning all-wrong groups into mixed ones, or lower it by making the model right on all eight tries. Either is possible here, and the post reports whichever happens.

[PENDING: r6a and figure F6.]

---

### What's next {#whats-next}

Post 10 runs post 8's loop on tool calls: GRPO on our tasks' training split, with execution match as the reward. Post 11 lets calls feed into further calls: a tool's result comes back, and the model uses it for the next step, which needs tasks with state, like a database, and a way to keep tool results out of the loss.

### Appendix: all notation {#appendix-all-notation}

The terms this post leans on; anything not listed is defined where it first appears. [Post 8's appendix](/posts/llm-architectures-learning-from-rewards/#appendix-all-notation) covers log-probs, sampling, pass@8 and GRPO.

| Term | Means | In this post |
| --- | --- | --- |
| tool, function | a program the model can ask to have run | 5 that run, 6 distractors |
| tool call | text naming a tool and its arguments, in a shape a program can parse | JSON between `<tool_call>` tags |
| JSON | a plain-text format for nested names and values | the tool list and every call |
| schema | a tool's name, description and typed parameters | one per tool in the prompt |
| parameter, argument | a value a tool takes; the value a call gives it | `date`, `"2026-04-04"` |
| chat template | the markers that wrap each turn of a conversation for an instruct model | Qwen2.5's, with its tool form |
| parse | read text into a structure a program can use | a tool name and its arguments |
| AST | abstract syntax tree: code's structure, not its characters | how expressions are compared; how BFCL reads Python-style calls |
| reference call | the call written down in advance as right | one per task |
| exact match | the same tool and arguments as the reference, after normalizing | printed beside execution match |
| execution match | running the call gives the reference's result | the headline, and post 10's reward |
| frozen clock | the fixed date and time every task assumes | Wednesday 2026-03-11, 09:30 |
| distractor | a tool offered but never the answer | 6 |
| no tool fits, irrelevance | a task where the right answer is no call; BFCL's name for it | §2, §3 |
| simple, multiple, parallel, parallel_multiple | BFCL's categories: one tool or several offered, one call or several | §2 |
| outcome | one of no call, unparseable, wrong function, wrong number of calls, wrong arguments, right; or declined, called anyway | §3 |
| token cap | the most new tokens a reply may have; a reply still going is cut off there | 512 |
| SFT | supervised fine-tuning: raising the log-prob of turns someone wrote | §4 |
| masked | read as context, not scored | system and user turns |
| real arm, control | training on ToolACE's calls; on random calls to the row's own tools | §4 |
| $$k$$, $$1/k$$ | tools offered in a row; the chance a uniform draw picks the right one | §4 |
| the three effects | format, choosing the tool, filling arguments | §5 |
| bootstrap interval | the middle 95% of a difference recomputed over tasks drawn with replacement | §5 |
| mixed group | a task's $$G$$ samples include right and wrong answers | §6, $$G = 8$$ |
| Milestone 0 | the first run, which picks the model | Setup |

### References

- Liu et al., [ToolACE: Winning the Points of LLM Function Calling](https://arxiv.org/abs/2409.00920) (ICLR 2025; arXiv v2) — the training data of §4. Abstract: "a comprehensive API pool of 26,507 diverse APIs" and "Our model and a subset of the data are publicly available"; §2.2.1: "three agents—user, assistant, and tool—each simulated by an LLM" and "four types of function-calling dialogs: single function calls, parallel function calls, dependent function calls, and non-tool-use dialogs"; §2.3: checks "without the need for actual execution"; App. E.2, without its mix of dialog types, "only 6.99% accuracy in irrelevance detection" (cited in §5). Dataset: [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) (Apache-2.0).
- Patil et al., [The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models](https://proceedings.mlr.press/v267/patil25a.html) (ICML 2025, PMLR 267:48371-48392) — §4.1's AST check, quoted in §2; App. C.2's category definitions, quoted in §2. The [leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) names `bfcl-eval` 2025.12.17 as the version it evaluates with; code in [gorilla](https://github.com/ShishirPatil/gorilla).
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) (2024) — §2: "adding two new tokens for tool functionality". Cited in §1.
- Qwen, [Function Calling](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html) (Qwen2.5 documentation) — the tool template of §1, and "Qwen2.5 were pre-trained with various types of templates that could support function calling".
- Qian et al., [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958) (NeurIPS 2025) — Table 1's irrelevance scores for raw and SFT models, cited in §5 with its caveats: its own prompt, and SFT data with written-out reasoning.
- Lin et al., [Hammer: Robust Function-Calling for On-Device Language Models via Function Masking](https://arxiv.org/abs/2410.04587) (arXiv v2; published at ICLR 2025 as [Robust Function-Calling for On-Device Language Model via Function Masking](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d45e0bfb5a39477d56b55c0824200008-Abstract-Conference.html)) — §4.2's "inverse relationship" between calling accuracy and irrelevance detection, cited in §5.

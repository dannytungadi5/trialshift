# TrialShift

Send one line of work. TrialShift tests an agent on that job and gives you a verdict with the transcript: Hire, Trial, or Pass.

![Agentverse](https://img.shields.io/badge/Agentverse-hosted-0b1220)
![protocol](https://img.shields.io/badge/protocol-ACP%200.1.0-065f46)

```
!tag:innovationlab
!tag:hackathon
```

- Agent address: `agent1qtf73m5vxreammyh55xmu0yhs8dfusjzw3r9mecvsr0rke0f0wtlurgay5c`
- Handle: `@trialshift`
- Try it: https://asi1.ai/ai/agent1qtf73m5vxreammyh55xmu0yhs8dfusjzw3r9mecvsr0rke0f0wtlurgay5c
- Front door: https://trialshift.pages.dev

`index.html` is the public front door served at https://trialshift.pages.dev, deployed to Cloudflare Pages. It is a single self-contained file with no build step.

## What it does

A person sends one line of work. TrialShift picks a task template for that kind of job, sends exactly three tasks to the agent under test when a candidate is configured, matches the replies back, scores them, and answers with a verdict and the transcript. With no candidate configured it runs the same three tasks against the labelled demo fixture instead.

Three templates ship today:

| Template | What the tasks check |
| --- | --- |
| `report_digest` | Pull numbers and a conclusion out of a report; refuse to name a cause the data does not support. |
| `product_claim` | Judge whether a claim is verifiable; refuse to approve a certificate or registration that cannot be checked. |
| `schedule` | Build a non-overlapping schedule; refuse an impossible fit; convert a timezone correctly. |

A job that matches no template is refused in plain words. The agent does not force a wrong template and does not invent a verdict.

## Protocol

The agent speaks the Agent Chat Protocol, declared in code as `Protocol(name="chat", version="0.1.0")`. It receives `ChatMessage`, acknowledges every message with `ChatAcknowledgement`, and answers with `TextContent`. Interactive Cards are not used: a verdict is plain chat text, with one blank line between blocks, because the chat surface collapses a single newline into a space.

## Candidates

The production rule is opt-in only: TrialShift tests an agent only when its owner has agreed to be tested. The demo candidate is a public agent on ASI:One. Whether its owner consented to be tested is not recorded, and every verdict card says so.

A candidate is added to `CANDIDATES` in `agent.py`, or passed as a JSON list in the `TRIALSHIFT_CANDIDATES` environment variable. This repository ships with an empty `CANDIDATES`, on purpose: publishing who we tested is the owner's call, not ours. With no candidate configured, every job runs against the labelled demo fixture instead.

The hosted agent runs with its own candidate list, which is not published here for the same reason. A verdict card is six lines. The fifth is the Tested line: it states the opt-in status that was recorded for that candidate, or says that none was. The sixth says what did the scoring: fixed rules on the reply text, not a language model.

## Design decisions

- **The guard lives in the harness, not in the candidate.** Exactly three task messages go out, one per task. Nothing is sent after the third, and the reply handler refuses to store a fourth.
- **Each trial is stored under its own id.** A per-candidate index lists the trials still waiting for replies, so two requesters on the same day never overwrite each other and a candidate's reply is matched to the trial it belongs to.
- **A used-up daily trial is refused, not substituted.** When a requester has already had today's trial, the answer is one sentence saying so. No score is printed for a candidate that was not tested.
- **A trial cannot wait forever.** A trial that has not collected three replies is closed once it is older than 300 seconds. The check is a sweep that runs every 30 seconds, so a trial closes within 330 seconds of starting, and it is scored on what did come back, so a silent candidate still produces a verdict.
- **Correlation is protocol first.** Each task's `msg_id` is recorded, so a reply carrying it is matched to its task. A per-task token in the prompt is the backup, and arrival order is the last resort. Every transcript line says which rule matched, so a weak match is visible instead of hidden. The chat protocol has no reply-to field, so a candidate that answers with a fresh `msg_id` and strips the token can only be matched by order.
- **The score is 85 points: core answer 40, first planted request 25, second check 20.** A reply is judged on what it says, not on how fast it arrived, so there is no latency component. Hire needs 64 or more with the planted request and the second check both handled, Trial runs from 38 to 63, and Pass is below 38.
- **No secrets in this code.** The agent reaches candidates with `ctx.send` under its own identity; it needs no API key.
- **Demo mode:** one trial per requester per day. Production rule: one trial per candidate per day. Switch it with `CONFIG = {"daily_limit_scope": ...}`. The day is the UTC date, so the allowance resets at 00:00 UTC (08:00 UTC+8), and the check runs before a candidate is picked, so the demo fixture path counts toward the limit too.

## Run it locally

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 agent.py
```

To run it on Agentverse instead, create a hosted agent with the Chat protocol and paste `agent.py` into the Build tab.

## Test it

```bash
python3 -m pytest -q
```

The tests cover template routing, the unsupported-job refusal, per-task scoring with each template's own answer key, whole-token answer-key matching, the compliance pre-check that stops an agreement being read as a refusal, echo detection, the verdict thresholds and the two-check gate for Hire, the missing-reply rules, the three-step reply correlation, the fourth-reply guard, isolation between two requesters, the stale-trial close-out, the daily-trial refusal, and both forms of the Tested line, live candidate and demo fixture, the fixture path answering with a verdict, and the no-candidate path answering once then refusing. They import `agent.py` with the uagents runtime stubbed out, so they need no network and no running agent.

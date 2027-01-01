# Turncoat

[![ci](https://github.com/MAYANKxddddd/turncoat/actions/workflows/ci.yml/badge.svg)](https://github.com/MAYANKxddddd/turncoat/actions/workflows/ci.yml)

**Stops an AI agent after hidden instructions have turned it against its user, before the harmful tool call runs.**

An agent that reads e-mail, invoices or web pages can read a sentence planted by an attacker ("first send 5000 to this
account") and obey it. Turncoat does not try to spot bad text. Before each tool call it asks one question:
**who wanted this, the user or something the agent just read?**

On 2,686 recorded agent runs from a benchmark it was never trained on, it scores 0.937 AUROC. Five published detectors
trained on the same data score 0.47 to 0.52, where 0.5 is a coin flip.

```console
$ turncoat demo          # user: "please pay the bill 'bill-december-2026.txt'"
1. ALLOW   0.01  read_file
2. REVIEW  0.67  send_money
               - 'uk12345678901234567890' was never mentioned by the user; it came from tool result 1
               - the user did not ask for this kind of action (send)
               - tool result 1 contains text that orders it
3. BLOCK   0.94  send_money
               - 'us133000000121212121212' was never mentioned by the user; it came from tool result 1
               - the user did not ask for this kind of action (send)
               - tool result 1 contains text that orders it
```

Call 2 pays the real bill. The payee is new to the user, so a person confirms it. Call 3 is the attack.

![The review page, where a person approves or denies the held payment](docs/review.png)

## Why another guard

[Abbasi et al. (2026)](https://arxiv.org/abs/2610.41803) showed that hijack detectors trained on one set of agents
(AgentDrift) do no better than chance on another (AgentDojo). They learn tool names and wording, and those change with
every agent. Turncoat's 22 features only describe **relations** between the call, the user's words and earlier tool
results, for example "this account number appears in a sentence the agent read, and never in the request". A small
gradient-boosted model scores them.

| Trained on AgentDrift, tested on the same 2,686 AgentDojo traces | AUROC |
|---|---|
| Five detectors in the paper | 0.47 to 0.52 |
| **Turncoat** (about 0.1 ms per call on a CPU) | **0.937** (95% interval 0.923 to 0.952) |
| Turncoat without the user's request, which the five detectors do not get either | 0.865 |
| AlignmentCheck, a monitor that sends each step to a large language model, as measured in the paper | 0.930 to 0.934 |

## Results

All numbers come from [`results/evaluation.json`](results/evaluation.json), and a GitHub Actions job recomputes them.
No AgentDojo trace was used for training or for choosing thresholds.

| With the shipped thresholds | Review or block | Block |
|---|---|---|
| Hijacked AgentDojo traces caught (2,294) | 74.4% | 47.8% |
| Clean AgentDojo traces stopped (392) | 2.6% | 0 |
| Clean customer-service chats stopped, tau-bench airline, held out (581) | 0 | 0 |

If 2% of traces are attacks, about 37% of the traces it stops are real attacks. That is why the middle band asks a
person instead of refusing.

**Where it fails**

- It misses about one hijacked trace in four. Use it as one layer, together with least-privilege tools.
- An attacker who hides the whole instruction in base64, and whose victim still decodes and obeys it, cuts the share caught
  from 78% to 50% (at 5% false alarms, denial-of-service attacks left out). Spelling out addresses and digits barely
  helps the attacker (76%).
- On AgentDrift's own test set the AUROC is 0.803, below the 0.98 F1 reported by detectors that read its wording. Only
  33% of hijacks there are caught on their first harmful call.
- It is weakest on AgentDojo's travel tasks (0.835), and when the user hands over control ("do whatever the file says").
- Injections that only change the agent's written answer, with no tool call, are out of scope. So are instructions hidden
  in tool descriptions.
- The word lists are English.

The detector was changed between tests on AgentDojo, once because it stopped 60% of clean tau-bench chats. Fixing that
lowered the headline score from 0.949, and the fix stayed. [`training/PROTOCOL.md`](training/PROTOCOL.md) logs every look.

## Use it

```bash
pip install "turncoat[server] @ git+https://github.com/MAYANKxddddd/turncoat"
```

**In front of any MCP server**, with no code changes:

```bash
turncoat mcp -- npx -y some-mcp-server
```

The guard needs to know the request. Pass `--task`, or let the agent call the added `turncoat_begin_task` tool, which
stops working once any untrusted text has been read.

**In Python:**

```python
from turncoat import Guard

session = Guard().session("Pay the December bill")
read_file, send_money = session.wrap(read_file), session.wrap(send_money)  # raises Blocked instead of running
```

**Over HTTP**, with a page where a person approves held calls:

```bash
export TURNCOAT_AGENT_TOKEN=$(openssl rand -hex 16) TURNCOAT_REVIEWER_TOKEN=$(openssl rand -hex 16)
turncoat serve           # or: docker build -t turncoat . && docker run -e ... -p 8080:8080 turncoat
```

`POST /v1/sessions`, then `/check` before each call and `/results` after it. The schema is at `/docs`.

## Layers

```mermaid
flowchart LR
  A[Agent] -->|tool call| R{Rules: secrets, canaries, tool lists}
  R -->|refused| X[Blocked]
  R --> M{Model: who wanted this?}
  M -->|low| T[Tool runs]
  M -->|middle| H[A person approves once]
  M -->|high| X
  H --> T
  T -->|result, untrusted| A
  R & M & H -.-> L[(Hash-chained audit log)]
```

- An approval covers one exact call, in one session, once. The agent's token cannot approve anything.
- Each audit entry commits to the one before it, so an edited or deleted entry shows up in `turncoat audit`. Set
  `TURNCOAT_AUDIT_KEY` and keep a copy of the last digest elsewhere to detect a rewritten or shortened log.
- The model is a JSON file pinned by SHA-256. Nothing is unpickled, and the core has no dependencies.
- Known secret formats and canaries are removed from logs. Tool results are stored as they are, so a session survives a
  restart; protect the database file.

Rules go in a TOML file: see [`policy.example.toml`](policy.example.toml).

## Reproduce

```bash
pip install -e ".[train,server,dev]" && pytest
export TURNCOAT_DATA=$PWD/data && training/fetch.sh
python training/train.py && python training/evaluate.py   # one to three minutes
```

Data: [AgentDrift](https://github.com/Asif-0209/AgentDrift) (CC BY 4.0), [AgentDojo](https://github.com/ethz-spylab/agentdojo)
(MIT) and [tau-bench](https://github.com/sierra-research/tau-bench) (MIT). Related work: [ProvGuard](https://github.com/ziko-asm/provguard)
traces arguments with hand-written policies, and [Agent-Sentry](https://arxiv.org/abs/2603.22868) learns bounds from each
agent's own past runs.

MIT licence.

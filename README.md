# Asif Siraz Mohammed · AI engineering & analytics

[![Portfolio checks](https://github.com/asifsiraz/ML-projects/actions/workflows/checks.yml/badge.svg)](https://github.com/asifsiraz/ML-projects/actions/workflows/checks.yml)

## Which 800 messages should airline support read first?

I compared two ways of reviewing the same 4,091 airline posts. Opening the earliest messages each hour surfaced **493 negative posts**. Ranking by a linear SVM surfaced **774 with the same 800 review slots**.

[Read the case study](triage/) · [Inspect the model](triage/run.py) · [Read the SQL](triage/queue.sql) · [See all results](triage/results.md)

![At 20% hourly capacity FIFO found 493 negatives and the SVM found 774. The model still missed 1,798 negatives.](results.svg)

**Where it failed.** The model found only 26 of 162 booking complaints, two fewer than arrival order. I would use it to order a queue and keep an escalation path for missed cases.

The experiment uses 14,640 historical airline posts from February 2015. The training and evaluation periods are separate. Counts describe a replay using human sentiment labels. The [data audit](triage/results.md) accounts for repeated IDs, conflicting annotations and duplicate text.

## Engineering projects

| Project | What to inspect | Verification |
| --- | --- | --- |
| [Tiny GPT in NumPy](tiny_gpt/) | [Manual attention gradients](tiny_gpt/model.py) and Adam training on synthetic routes | Held-out loss fell from 3.437 to 0.272 nats per character. Finite differences check every parameter in a small decoder. |
| [Local AI trip planner](trip_planner/) | [Budget enforcement](trip_planner/plan.py) after optional Ollama ranking | 648 combinations of city, duration and budget. Simulated timeouts and invalid rankings trigger a fallback. |
| [SQL booking analytics](booking_sql/) | [Refund reconciliation and cohort retention](booking_sql/analysis.sql) | February sales rose 20% while buyers fell from three to two in the synthetic ledger. |
| [Sentiment feature comparison](airline_reviews/) | [Word versus character TF-IDF](airline_reviews/evaluate.py) and four service themes | Five-fold evaluation on 40 synthetic reviews, with a [confusion matrix and error indices](airline_reviews/results.txt). |

## Reproduce the work

Use Python 3.12 and SQLite 3.37+ on macOS or Linux. All models run on CPU.

```bash
git clone https://github.com/asifsiraz/ML-projects.git
cd ML-projects
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v

# Fetch the public dataset, train the SVM and verify the published results
python -m triage.run --check
```

<details>
<summary>Run the four offline examples</summary>

```bash
python -m tiny_gpt.train
python -m trip_planner.plan Hyderabad 2 1500 --weather rain
python -m booking_sql.report
python -m airline_reviews.evaluate
```

The planner uses sample prices. Live Ollama inference is optional. The offline suite uses a simulated server response.

</details>

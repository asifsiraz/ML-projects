# Asif Siraz Mohammed · AI engineering & analytics

Four projects explore travel planning, language modelling and airline customer behaviour. Each runs locally on CPU with a small dataset or built-in examples.

| Project | Engineering decision | Inspect the work |
| --- | --- | --- |
| [AI Trip Planner](trip_planner/) | Let an optional local LLM rank activities. Validate every ID and enforce the budget in Python. | [Planner and fallback](trip_planner/plan.py) |
| [Tiny GPT from scratch](tiny_gpt/) | Implement multi-head causal attention, backpropagation and Adam in NumPy. Check derivatives numerically. | [Decoder](tiny_gpt/model.py) · [Training](tiny_gpt/train.py) |
| [Airline sentiment analysis](airline_reviews/) | Compare two TF-IDF representations against a majority baseline and investigate classification errors. | [Evaluation](airline_reviews/evaluate.py) · [Confusion matrix](airline_reviews/results.txt) |
| [SQL booking analytics](booking_sql/) | Reconcile split refunds and measure retention without counting repeat buyers twice. | [Queries](booking_sql/analysis.sql) · [Cohorts](booking_sql/results.md) |

## Two findings from the sample data

![Synthetic results. Character SVM macro F1 was 0.723. February net sales grew 20 percent while the buyer count fell from three to two.](results.svg)

The sentiment comparison uses 40 synthetic reviews. The SQL case uses 12 synthetic bookings. Open the project folders for assumptions, limitations and examples of where the models fail.

## Run all four projects

Use Python 3.12 and SQLite 3.37+ on macOS or Linux. The offline demos require no API keys or model downloads.

```bash
git clone https://github.com/asifsiraz/ML-projects.git
cd ML-projects
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m trip_planner.plan Hyderabad 2 1500 --weather rain
python -m tiny_gpt.train
python -m airline_reviews.evaluate
python -m booking_sql.report
python -m unittest -v
```

The planner selects two activities for ₹1,250 using sample prices. Tiny GPT trains for 600 updates on a synthetic route grammar and prints held-out loss before and after training.

## Verification

[Core tests](test_portfolio.py) check causal masking, finite-difference gradients, simulated model responses and invalid rankings. [Additional tests](test_cases.py) cover 648 planner inputs, refund reconciliation, empty months, duplicate reviews and reproducibility of both reports. The optional Ollama server is outside the offline suite.

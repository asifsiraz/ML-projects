# AI engineering projects · Asif Siraz Mohammed

Three Python projects explore how to constrain model outputs, train a small language model and evaluate a text classifier.

| Project | Engineering question | Evidence |
| --- | --- | --- |
| [AI Trip Planner](trip_planner/) | How can a planner respect a budget when a language model proposes an expensive itinerary? | Validated rankings, exact budget checks and a fallback when inference fails |
| [Tiny GPT](tiny_gpt/) | How does a decoder learn to predict the next character? | NumPy forward and backward passes, numerical gradient checks and a held-out experiment |
| [British Airways reviews](airline_reviews/) | What can a classifier learn from automatically labelled reviews? | Original exploratory notebook and a separate split-first evaluation pipeline |

## Run the demos

Tested with Python 3.12 on CPU. Run from the repository root. The default demos need no API keys, downloaded weights or private data.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m trip_planner.plan Hyderabad 2 1500 --weather rain
python -m tiny_gpt.train
python -m unittest -v
```

The planner returns two activities for ₹1,250. The training demo prints initial and final held-out loss, then samples routes. [The tests](test_portfolio.py) run offline, including a simulated local model response. The original NLP notebook has separate dependencies and requires network access.

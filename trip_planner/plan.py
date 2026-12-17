"""Constrained itinerary planning with optional local model ranking."""
import argparse
import json
from http.client import HTTPException
from itertools import combinations
from urllib.request import Request, urlopen

# Illustrative one-person day packages, in INR. Each tuple is name, cost, indoor.
CATALOG = {
    "hyderabad": [("Old City walk", 650, False), ("Museum tour", 800, True),
                  ("Lake trail", 450, False), ("Craft workshop", 1100, True)],
    "goa": [("Beach walk", 500, False), ("Heritage museum", 750, True),
            ("Fort trail", 600, False), ("Cooking class", 1200, True)],
}


def rank_local(model, preference, options, weather):
    prompt = ("Rank all activity IDs for the traveller. Prefer indoor activities in rain. "
              'Return JSON only, e.g. {"ids":[2,0,1,3]}. Input: ' +
              json.dumps(dict(preference=preference, weather=weather,
                              options=dict(enumerate(options)))))
    payload = dict(model=model, prompt=prompt, format="json", stream=False,
                   options={"temperature": 0})
    request = Request("http://127.0.0.1:11434/api/generate",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=20) as response:
        data = json.load(response)
    if not isinstance(data, dict) or not isinstance(data.get("response"), str):
        raise ValueError("Missing response")
    result = json.loads(data["response"])
    return result.get("ids") if isinstance(result, dict) else None


def plan(city, days, budget, weather="unknown", ranker=None):
    options = CATALOG.get(city.strip().lower()) if isinstance(city, str) else None
    if not options or type(days) is not int or not 1 <= days <= len(options):
        raise ValueError("Choose Hyderabad or Goa and 1–4 days")
    if type(budget) is not int or budget < 0:
        raise ValueError("Budget must be a nonnegative integer in INR")
    if weather not in ("rain", "clear", "unknown"):
        raise ValueError("Unsupported weather scenario")
    warnings = [] if weather != "unknown" else ["Weather unavailable"]
    order = sorted(range(len(options)), key=lambda i: (
        weather == "rain" and not options[i][2], options[i][1]))
    source = "rules"
    if ranker:
        try:
            ids = ranker(options, weather)
            if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
                    or sorted(ids) != list(range(len(options)))):
                raise ValueError("Expected a permutation of activity IDs")
            order, source = ids, "local model"
        except (ValueError, OSError, HTTPException):
            warnings.append("Model unavailable or invalid ranking. Used rules.")

    # Maximize filled days first, then choose the earliest feasible ranked subset.
    for count in range(days, -1, -1):
        for choice in combinations(order, count):
            cost = sum(options[i][1] for i in choice)
            if cost <= budget:
                if count < days:
                    warnings.append("Insufficient budget for every day")
                return dict(city=city, ranking=source, total_inr=cost,
                            unfilled_days=days-count, warnings=warnings,
                            itinerary=[dict(day=d, activity=options[i][0],
                                            cost_inr=options[i][1])
                                       for d, i in enumerate(choice, 1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("city")
    parser.add_argument("days", type=int)
    parser.add_argument("budget", type=int)
    parser.add_argument("--weather", default="unknown")
    parser.add_argument("--model", help="Installed Ollama model")
    parser.add_argument("--preference", default="local history")
    args = parser.parse_args()
    ranker = None
    if args.model:
        def ranker(options, weather):
            return rank_local(args.model, args.preference, options, weather)
    try:
        print(json.dumps(plan(args.city, args.days, args.budget, args.weather, ranker), indent=2))
    except ValueError as exc:
        parser.error(str(exc))

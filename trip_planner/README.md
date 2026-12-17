# AI Trip Planner

A local model can suggest priorities. Python owns the activity catalogue, prices and final budget decision. This CLI prototype uses illustrative costs for one person in Goa or Hyderabad, with one activity per day. Travel and accommodation are excluded.

```bash
python -m trip_planner.plan Hyderabad 2 1500 --weather rain
python -m trip_planner.plan Goa 3 500
# Optional, with Ollama running locally and the selected model installed
python -m trip_planner.plan Goa 2 2000 --model qwen2.5:3b --preference "cooking and history"
```

## Trace a decision

For Hyderabad in rain, the rules rank indoor activities first. The museum and workshop together cost ₹1,900. At ₹1,500 the planner keeps the museum (₹800) and picks the lake trail (₹450). Rain is a preference. A hard indoor requirement would need to filter activities before optimization.

1. [Validate](plan.py) the city, duration (1–4 days) and integer budget. Weather is a supplied scenario.
2. If requested, ask Ollama for a permutation of catalogue IDs. Reject missing, duplicated, invented or non-integer IDs. Fall back to rules on invalid output or a connection failure. Free-text preferences apply only in model mode.
3. Search subsets by decreasing number of filled days, breaking ties by rank order. Report any missing days and warnings.

With four activities there are at most 16 subsets. A larger catalogue would need a different search strategy, such as dynamic programming over days and budget. Live pricing, forecasts and bookings are outside this demo.

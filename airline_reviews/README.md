# Airline reviews · sentiment and service themes

**Can fragments of words help a small classifier?** Compare a majority baseline with two linear support vector machines on the same five stratified folds. [Run the analysis](evaluate.py) or [inspect the predictions summary](results.txt).

```bash
python -m airline_reviews.evaluate
python -m airline_reviews.evaluate airline_reviews/sample.csv
```

The default [40 examples](sample.csv) are hand-written synthetic reviews with binary labels. Each review is held out exactly once. The pipeline learns TF-IDF vocabulary and weights inside each training fold. Macro F1 gives each class equal weight.

| Representation | Macro F1 |
| --- | ---: |
| Majority class | 0.333 |
| Words and word pairs | 0.449 |
| Within-word character sequences of length 3–5 | 0.723 |

Character features share fragments between words like “delay” and “delayed”. They won this comparison, but the sample is small and the same folds informed model selection. Use an independent set of human-labelled passenger reviews before making a real-world performance claim.

## Inspect a failure

The character model missed 7 of 20 negative reviews. For example, “My suitcase arrived badly damaged” was classified as positive. Several positive examples also mention arrival. To investigate, add paired examples that change only the condition of the luggage, then test on unseen wording.

The theme report counts **crew, baggage, delays and food** once per review per theme. A review can mention several themes. Counts use the original whole-review label. A compliment about staff and a complaint about baggage in one sentence would require separate aspect labels to score each independently.

## Data provenance

The [historical British Airways notebook](https://github.com/asifsiraz/ML-projects/blob/5eeb2297e34e51ca3c1397e34c5649ba23f7d3f4/airline_reviews/British_Airways_Reviews.ipynb) documents BeautifulSoup collection, VADER labelling and tree models. Its saved matrix has 1,000 rows. Its vocabulary was fitted before splitting, which leaks information. The current offline pipeline addresses that issue. The historical notebook depends on a live site and is excluded from the test suite.

For other data, pass a UTF-8 CSV with columns `reviews,sentiment`. Provide five or more distinct examples per class. The loader normalizes case and whitespace, collapses duplicates and rejects conflicting labels. Automatically generated labels measure agreement with the labelling method.

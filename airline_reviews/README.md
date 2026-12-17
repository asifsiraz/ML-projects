# British Airways review sentiment

The [original exploration](British_Airways_Reviews.ipynb) collected reviews from Skytrax. The saved TF-IDF matrix has 1,000 rows and 5,229 features. VADER scores supplied the labels for random forest and gradient boosting experiments.

## Why a separate evaluation?

The notebook fits TF-IDF before splitting, so test documents influence vocabulary and inverse document frequencies. It also compares configurations on the test set. The [standalone baseline](evaluate.py) normalizes whitespace and case, removes exact duplicates, rejects conflicting labels, and splits 80/20 before fitting TF-IDF and a linear SVM. It reports precision, recall, F1 and support per class.

Supply a UTF-8 CSV with columns `reviews` (raw text) and `sentiment` (label). Use enough examples of each class for both splits. The notebook's initial CSV contains only reviews. To pair it with the notebook labels, run this after sentiment assignment with the original row order intact.

```python
raw = pd.read_csv("BA_reviews.csv")
raw["sentiment"] = dataset["sentiment"].to_numpy()
raw[["reviews", "sentiment"]].to_csv("labelled.csv", index=False)
```

From the repository root, pass the exported file path.

```bash
python -m airline_reviews.evaluate labelled.csv
```

With VADER labels, the report measures agreement with a heuristic. Human-labelled held-out reviews would be needed to estimate agreement with passengers' intended sentiment. No independent accuracy result is claimed. The offline tests use synthetic rows to exercise the pipeline.

The historical notebook depends on the live website, pandas, requests, Beautiful Soup, NLTK resources, tqdm, Matplotlib, wordcloud and scikit-learn. Its saved outputs document a past run. The standalone baseline only needs the root requirements.

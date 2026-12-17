# Which airline messages should support read first?

A support desk has time to read one in five messages each hour. Can it find more negative feedback by ranking messages instead of opening them in arrival order?

**Recommendation:** Use the model to prioritize the first pass. Keep a route for customers to escalate unresolved issues. At 20% capacity the model missed 1,798 negatives, including 136 of 162 booking problems. Negative sentiment alone cannot establish urgency.

[Replay code](run.py) · [Queue SQL](queue.sql) · [Results by reason and capacity](results.md) · [Tests](../test_triage.py)

## Reproduce the experiment

From the repository root after installing the [requirements](../requirements.txt), run either command.

```bash
# Download the pinned CSV in memory and compare every report row
python -m triage.run --check

# Or use a previously downloaded copy of the same file
python -m triage.run --csv /path/to/Tweets.csv --check
```

**Data:** CrowdFlower's [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), February 2015. The script verifies a [pinned CSV mirror](https://github.com/ruchitgandhi/Twitter-Airline-Sentiment-Analysis/blob/5df62f6635eb24008e26dc31a006fea6d89101ba/Tweets.csv) with SHA-256 before parsing. The repository stores aggregate outcomes only.

## How the replay works

1. **Audit labels.** Collapse 155 repeated ID occurrences. Exclude all 47 IDs with disagreements in text, label or negative reason. Remove handles and URLs, lowercase and collapse whitespace. Keep only the earliest occurrence of each nonempty normalized message.
2. **Simulate a future inbox.** Train through February 22. Hold February 23–24 for evaluation. All timestamps share UTC−08:00. The last day is partial. Authors can recur across days.
3. **Learn from text.** Fit unigram and bigram TF-IDF on training messages only. Ignore features appearing in fewer than two documents. A linear SVM learns a sparse binary classifier for negative versus neutral or positive. Rank by signed margin. The score is not a calibrated probability. Complaint reason, airline, confidence and user metadata never enter the model.
4. **Enforce equal capacity.** After each clock hour, SQLite assigns two row numbers per message. One orders by arrival time, the other by decreasing margin. Ties use time then ID. Both queues receive the same number of slots, rounded down each hour. This yields 800 slots across 4,091 messages.
5. **Measure the trade-off.** Precision divides 774 negatives by 800 opened messages. Recall divides the same 774 by all 2,572 negatives. Review capacity limits recall to 31.1% even with perfect ranking. The replay counts only the first pass and assumes equal review time per message.

## Where the model loses

The ranked queue found **109 lost-luggage complaints versus 44** in arrival order. For **booking problems, it found 26 versus 28**. A useful follow-up is to examine booking language in a separate validation period before changing the ranking policy. Tuning on these two test days would inflate confidence in a revised result.

The experiment covers a short historical sample of public posts. It measures agreement with sentiment annotations. It cannot establish reduced response time, greater customer satisfaction or performance on a current inbox.

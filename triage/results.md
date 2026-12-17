# Replay results · 23–24 February 2015

From 14,640 rows, collapse 155 repeated IDs, exclude 47 IDs with conflicting annotations and skip 207 empty or repeated normalized messages.

Train on 10,140 messages through 22 February. Score 4,091 later messages across 36 hourly batches, including 2,572 negatives.

Average precision across the full holdout is 0.926. Negative prevalence is 0.629.

## Same review capacity for both queues

| Hourly budget | Reviewed | FIFO negatives | SVM negatives | Gain | SVM precision | SVM recall |
| --- | --- | --- | --- | --- | --- | --- |
| 10% | 393 | 241 | 386 | 145 | 98.2% | 15.0% |
| 20% | 800 | 493 | 774 | 281 | 96.8% | 30.1% |
| 30% | 1211 | 752 | 1159 | 407 | 95.7% | 45.1% |
| 50% | 2038 | 1270 | 1818 | 548 | 89.2% | 70.7% |
| 100% | 4091 | 2572 | 2572 | 0 | 62.9% | 100.0% |

## Coverage at 20% capacity

| Annotated reason | Negatives | FIFO found | SVM found | SVM recall (%) |
| --- | --- | --- | --- | --- |
| Customer Service Issue | 885 | 177 | 307 | 34.7 |
| Can't Tell | 375 | 71 | 40 | 10.7 |
| Late Flight | 364 | 78 | 129 | 35.4 |
| Lost Luggage | 251 | 44 | 109 | 43.4 |
| Cancelled Flight | 207 | 39 | 91 | 44.0 |
| Flight Booking Problems | 162 | 28 | 26 | 16.0 |
| Bad Flight | 143 | 23 | 22 | 15.4 |
| Flight Attendant Complaints | 127 | 21 | 31 | 24.4 |
| longlines | 38 | 5 | 11 | 28.9 |
| Damaged Luggage | 20 | 7 | 8 | 40.0 |

Source and definitions are in the [case study](README.md).

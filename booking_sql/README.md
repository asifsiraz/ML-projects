# Airline bookings · revenue and customer retention

**Did February growth come from more buyers?** In this synthetic quarter, net ticket sales grew 20% in February while buyers fell from three to two. Customer A bought two tickets worth ₹8,000 combined, accounting for 61% of February sales. Check repeat purchases per buyer before attributing revenue growth to acquisition.

[SQL queries](analysis.sql) · [Schema and sample rows](data.sql) · [Full results](results.md)

Run `python -m booking_sql.report` from the repository root. Python opens an in-memory SQLite database, runs the SQL and prints the tables. Requires SQLite 3.37+ for strict tables.

## How the totals reconcile

| Step | Counting unit | Decision |
| --- | --- | --- |
| Refunds | Booking | Sum partial refunds first. Booking 1 has ₹300 and ₹700 refunded against ₹4,000. Its remaining value is ₹3,000. |
| Sales | Calendar month | Exclude cancellations and fully refunded tickets. Assign refunds to the original booking month. Calculate growth with LAG and keep it undefined after a zero month. |
| Retention | Customer and month | Group by first positive-net booking month. Count active buyers once per month, even if they book twice. |

Three January buyers form the first cohort. A returned in February and C returned in March. Both months show 33.33% retention, although the returning customers differ. This metric allows reactivation. The data ends in March, so later retention is unknown.

The observation window is fixed at Q1 2026. Earlier customer history, refund timing and operating costs are outside this dataset.

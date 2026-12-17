-- Each completed local clock hour has its own fixed review budget.
-- Use the same timestamp and ID tie-breaks for both queues.
CREATE VIEW ranked AS
SELECT *,
       COUNT(*) OVER (PARTITION BY hour) AS volume,
       ROW_NUMBER() OVER (PARTITION BY hour ORDER BY stamp, id) AS fifo,
       ROW_NUMBER() OVER (PARTITION BY hour ORDER BY score DESC, stamp, id) AS priority
FROM predictions;

CREATE VIEW queue AS
WITH budgets(pct) AS (VALUES (10), (20), (30), (50), (100))
SELECT *, volume * pct / 100 AS slots,
       priority <= volume * pct / 100 AS chosen,
       fifo <= volume * pct / 100 AS first_in
FROM ranked CROSS JOIN budgets;

CREATE VIEW performance AS
SELECT pct, SUM(chosen) AS reviewed, SUM(first_in) AS fifo_reviewed,
       SUM(negative) AS total_negative,
       SUM(first_in * negative) AS fifo_hits, SUM(chosen * negative) AS hits,
       SUM((chosen - first_in) * negative) AS extra
FROM queue GROUP BY pct;

CREATE VIEW coverage AS
SELECT reason, COUNT(*) AS total, SUM(first_in) AS fifo_hits, SUM(chosen) AS hits,
       ROUND(100.0 * AVG(chosen), 1) AS coverage_pct
FROM queue WHERE pct = 20 AND negative = 1
GROUP BY reason;

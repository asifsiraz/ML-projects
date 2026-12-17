-- Aggregate refunds before joining so split refunds cannot duplicate fares.
CREATE VIEW ledger AS
WITH totals AS (
    SELECT booking_id, SUM(amount) AS refunded
    FROM refunds GROUP BY booking_id
)
SELECT b.id, b.customer, substr(b.booked, 1, 7) AS month,
       b.fare - COALESCE(t.refunded, 0) AS net_inr
FROM bookings b LEFT JOIN totals t ON b.id = t.booking_id
WHERE b.status = 'paid';

-- Include empty months. A zero prior month has undefined percentage growth.
CREATE VIEW calendar AS
WITH RECURSIVE months(m) AS (
    SELECT '2026-01-01'
    UNION ALL
    SELECT date(m, '+1 month') FROM months WHERE m < '2026-03-01'
)
SELECT substr(m, 1, 7) AS month FROM months;

CREATE VIEW monthly AS
WITH sales AS (
    SELECT c.month, COUNT(l.id) AS tickets, COUNT(DISTINCT l.customer) AS buyers,
           COALESCE(SUM(l.net_inr), 0) AS net_inr
    FROM calendar c LEFT JOIN ledger l ON c.month = l.month AND l.net_inr > 0
    GROUP BY c.month
), comparison AS (
    SELECT *, LAG(net_inr) OVER (ORDER BY month) AS prior FROM sales
)
SELECT month, tickets, buyers, net_inr,
       ROUND(100.0 * (net_inr - prior) / NULLIF(prior, 0), 2) AS growth_pct
FROM comparison;

-- Each buyer contributes at most once per month, even with multiple tickets.
CREATE VIEW retention AS
WITH activity AS (
    SELECT DISTINCT customer, month FROM ledger WHERE net_inr > 0
), first_sale AS (
    SELECT customer, MIN(month) AS cohort FROM activity GROUP BY customer
), counts AS (
    SELECT f.cohort, c.month, COUNT(*) AS buyers, COUNT(a.customer) AS active
    FROM first_sale f JOIN calendar c ON c.month >= f.cohort
    LEFT JOIN activity a ON a.customer = f.customer AND a.month = c.month
    GROUP BY f.cohort, c.month
)
SELECT cohort, month, buyers, active, ROUND(100.0 * active / buyers, 2) AS retained_pct
FROM counts;

-- Synthetic INR ticket sales. The reporting period ends March 31, 2026.
CREATE TABLE bookings (
    id INTEGER PRIMARY KEY,
    customer TEXT NOT NULL,
    booked TEXT NOT NULL CHECK (date(booked) IS NOT NULL AND booked = date(booked)),
    fare INTEGER NOT NULL CHECK (fare > 0),
    status TEXT NOT NULL CHECK (status IN ('paid', 'cancelled'))
) STRICT;

CREATE TABLE refunds (
    id INTEGER PRIMARY KEY,
    booking_id INTEGER NOT NULL REFERENCES bookings(id),
    amount INTEGER NOT NULL CHECK (amount > 0)
) STRICT;

INSERT INTO bookings VALUES
    (1, 'A', '2026-01-01', 4000, 'paid'),
    (2, 'B', '2026-01-12', 3000, 'paid'),
    (3, 'C', '2026-01-24', 5000, 'paid'),
    (4, 'D', '2026-01-31', 8000, 'cancelled'),
    (5, 'A', '2026-02-01', 4200, 'paid'),
    (6, 'A', '2026-02-02', 3800, 'paid'),
    (7, 'D', '2026-02-18', 5200, 'paid'),
    (8, 'B', '2026-02-19', 4100, 'paid'),
    (9, 'C', '2026-03-11', 3500, 'paid'),
    (10,'D', '2026-03-15', 5300, 'paid'),
    (11,'E', '2026-03-20', 3200, 'paid'),
    (12,'F', '2026-03-29', 4000, 'paid');
INSERT INTO refunds VALUES
    (1, 1, 300), (2, 1, 700), (3, 8, 4100), (4, 10, 300);

# Model Card: No-Show Prediction

Predicts the probability that a customer misses an appointment, so staff can send a reminder.

## Data

Public Kaggle "Medical Appointment No Shows" data (Brazil, 2016), about 110,000 appointments, roughly 20% missed. It covers medical visits, so results may not carry over to salons or other businesses.

## Features

| Feature | Notes |
|---|---|
| `age` | Median is filled in when unknown. The live agent does not collect age. |
| `days_until_appointment` | Booking day to appointment day. |
| `past_no_shows` | Only misses whose appointment day was before the booking day. |
| `day_of_week` | Appointment weekday. |

The dataset has no appointment times, so hour of day is **not** a model feature. The API still accepts `appointment_hour`; only the rule fallback uses it.

## Results

Trained on earlier appointment days, tested on the latest ones (26,450 appointments from 2016-06-01).

| Model | ROC-AUC | PR-AUC | Brier (lower is better) |
|---|---:|---:|---:|
| Always predict the base rate | 0.500 | 0.185 | 0.151 |
| Logistic regression | 0.664 | 0.293 | 0.145 |
| **Histogram gradient boosting** | **0.727** | **0.332** | **0.137** |

This is a modest model: useful for ordering reminders, not for refusing or penalising a customer. The shipped file is refitted on all rows after this test.

## Correction

An earlier version reported about 0.91 ROC-AUC. That number was invalid: appointment hour had been generated from the label itself, which leaked the answer. The feature was removed, `past_no_shows` was limited to outcomes known at booking time, and the random split was replaced with a split by time.

Reproduce with `python -m ml.train`; numbers are written to `ml/metrics.json`.

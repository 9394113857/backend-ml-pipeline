# ML Pipeline Behavior

## Pipeline Execution

The ML pipeline runs on a schedule (or manually via GitHub Actions).

During every execution, the pipeline performs the following steps:

1. Connects to the Events Database.
2. Fetches all user events.
3. Filters useful events.
4. Generates feature data.
5. Ranks recommendations.
6. Upserts recommendations into the Recommendations Database.
7. Completes successfully.

---

## Does Every Run Produce Different Results?

**No.**

The output depends entirely on the input data.

### Case 1: No New Website Activity

If there are:

- No new users
- No product views
- No clicks
- No purchases
- No new events

then the Events Database remains unchanged.

Example:

Run 1

Events fetched: 973

Useful events: 778

Final recommendations: 17

↓

No website activity

↓

Run 2

Events fetched: 973

Useful events: 778

Final recommendations: 17

The pipeline processes the same data and generates the same recommendations.

---

### Case 2: New Website Activity

If users interact with the website after the previous pipeline run:

- New user registrations
- Product views
- Clicks
- Cart additions
- Purchases
- Ratings
- Other tracked events

then the Events Database changes.

Example:

Run 1

Events fetched: 973

↓

Users interact with the website

↓

Run 2

Events fetched: 995

Useful events: 795

Final recommendations: 19

The recommendations are updated because new event data is available.

---

## Pipeline Logic

```
Website Users
      │
      ▼
Events Database
      │
      ▼
GitHub Actions
      │
      ▼
ML Pipeline
      │
      ▼
Feature Engineering
      │
      ▼
Ranking Algorithm
      │
      ▼
Recommendations Database
```

---

## Important Note

The ML pipeline **does not generate random recommendations.**

It always uses the latest available event data.

Therefore:

- Same input data → Same recommendations
- New input data → Updated recommendations

This makes the recommendation system deterministic, repeatable, and reliable.

---

## Conclusion

The scheduled GitHub Actions workflow can safely run every day.

- If there is no new website activity, the recommendations remain the same.
- If new user events are recorded, the pipeline automatically generates updated recommendations without requiring any code changes.

# ===============================================================
# ML_PIPELINE_CURRENT_VS_FUTURE_AI_ROADMAP.md
# ===============================================================
# ML Recommendation Pipeline
# Current Implementation vs Future AI/ML Pipeline
# ===============================================================

# Purpose

This document explains:

1. Current ML pipeline architecture
2. Current limitations
3. Future AI/ML enhancements
4. Target production-grade pipeline architecture

==================================================================
CURRENT ML PIPELINE
==================================================================

Pipeline Type

Rule-Based Recommendation Pipeline

Execution

GitHub Actions (Scheduled Daily)

Input

user_events table

Output

recommendations table

Model

No Machine Learning model

Recommendation Logic

Weighted event scoring

==================================================================
CURRENT PIPELINE FLOW
==================================================================

GitHub Actions

↓

Read Environment Variables

↓

Connect to Database

↓

Read User Events

↓

Clean Data

↓

Assign Fixed Event Weights

↓

Aggregate Scores

↓

Rank Products

↓

Top K Recommendations

↓

Upsert Recommendations

↓

Pipeline Completed

==================================================================
CURRENT EVENTS CAPTURED
==================================================================

Currently Used Events

view_product

add_to_cart

checkout

order_cancelled

Current Weights

view_product       = 1

add_to_cart        = 3

checkout           = 5

order_cancelled    = -3

Current Logic

Every event has a manually assigned weight.

Final Score

=

Sum of all event weights

Example

User A

View Laptop

+

View Laptop

+

Add Laptop

+

Checkout Laptop

Score

1

+

1

+

3

+

5

=

10

Recommendation Rank

Laptop becomes Rank 1

==================================================================
CURRENT FEATURE BUILDING
==================================================================

Input

user_id

product_id

event_type

Generated Features

score

rank

Only Two Features

Interest Score

Ranking

No additional feature engineering.

==================================================================
CURRENT DATA CLEANING
==================================================================

Convert object_id to integer

↓

Remove invalid rows

↓

Keep only product events

↓

Remove zero score events

Simple preprocessing only.

==================================================================
CURRENT RANKING
==================================================================

Group By

User

+

Product

↓

Sum Scores

↓

Sort Descending

↓

Take Top K

K = 10

==================================================================
CURRENT DATABASE OUTPUT
==================================================================

recommendations

Columns

user_id

product_id

score

rank

created_at

updated_at

==================================================================
CURRENT LIMITATIONS
==================================================================

No Machine Learning

No Model Training

No Feature Engineering

No User Embeddings

No Product Embeddings

No Time Decay

No Collaborative Filtering

No Content-Based Filtering

No Deep Learning

No Recommendation Explanations

No Confidence Score

No Similar Product Learning

No Cold Start Strategy

No Online Learning

No Model Evaluation

No Model Versioning

No A/B Testing

==================================================================
FUTURE EVENT CAPTURE STRATEGY
==================================================================

Current

4 Events

Future

Product View

Category View

Brand View

Search

Search Click

Search Suggestion Click

Filter Selection

Sort Selection

Wishlist Add

Wishlist Remove

Cart Add

Cart Remove

Checkout Started

Purchase Completed

Order Cancelled

Refund

Review Added

Rating Given

Share Product

Compare Product

Coupon Applied

Recently Viewed

Recommendation Click

Recommendation Ignore

Recommendation Hide

Banner Click

Time On Product Page

Scroll Depth

Voice Search

AI Chat Recommendation

Image Search

Location Based Search

Repeat Purchase

==================================================================
EVENT IMPORTANCE
==================================================================

Current

Static

Future

Learn Automatically

Instead of

View = 1

Cart = 3

Checkout = 5

Model learns

Which events matter

How much they matter

When they matter

==================================================================
FUTURE FEATURE ENGINEERING
==================================================================

User Features

Purchase Frequency

Average Basket Size

Average Spend

Favorite Category

Favorite Brand

Preferred Price Range

Purchase Time

Last Active

Recency

Frequency

Monetary Value

Customer Lifetime Value

Engagement Score

Session Count

Search Frequency

Wishlist Size

Review Activity

Return Rate

Product Features

Popularity Score

Trending Score

Sales Velocity

Conversion Rate

Click Through Rate

Average Rating

Review Count

Inventory Score

Discount Percentage

Brand

Category

Price Bucket

Image Embedding

Text Embedding

Description Embedding

Category Embedding

Session Features

Session Duration

Pages Viewed

Products Viewed

Clicks

Exit Page

Entry Source

Bounce Rate

Time Between Events

==================================================================
FUTURE FEATURE STORE
==================================================================

Current

Features generated every run.

Future

Dedicated Feature Store

Reusable Features

Versioned Features

Feature Validation

Online Features

Offline Features

==================================================================
FUTURE ML MODELS
==================================================================

Phase 1

Weighted Recommendation

(Current)

↓

Phase 2

Popularity Model

↓

Phase 3

Collaborative Filtering

ALS

LightFM

Matrix Factorization

↓

Phase 4

Content Based Recommendation

TF-IDF

Sentence Transformers

Embeddings

↓

Phase 5

Hybrid Recommendation

Collaborative

+

Content

+

Popularity

↓

Phase 6

Deep Learning

Neural Collaborative Filtering

DeepFM

Wide & Deep

TensorFlow Recommenders

Two Tower Model

Sequential Recommendation

Transformer Recommendation

==================================================================
FUTURE TRAINING PIPELINE
==================================================================

Collect Events

↓

Validate Data

↓

Clean Data

↓

Feature Engineering

↓

Train Model

↓

Hyperparameter Tuning

↓

Evaluate Model

↓

Compare Previous Model

↓

Save Best Model

↓

Register Model

↓

Deploy Model

↓

Generate Recommendations

↓

Store Recommendations

==================================================================
MODEL EVALUATION
==================================================================

Current

None

Future

Precision@K

Recall@K

MAP

MRR

NDCG

AUC

Coverage

Novelty

Diversity

Click Through Rate

Purchase Conversion

==================================================================
MODEL VERSIONING
==================================================================

Current

None

Future

Version Every Model

Example

Recommendation Model

v1.0

↓

v1.1

↓

v2.0

↓

v3.0

Rollback Support

Performance Comparison

Experiment Tracking

==================================================================
ONLINE RECOMMENDATION
==================================================================

Current

Recommendations generated once per day.

Future

Near Real-Time

User views product

↓

Event saved

↓

Feature updated

↓

Inference

↓

New recommendations immediately

==================================================================
COLD START STRATEGY
==================================================================

Current

No solution.

Future

New User

↓

Trending Products

Popular Categories

Location Based Recommendations

New Product

↓

Content Based Similarity

Category Matching

Brand Similarity

Embedding Search

==================================================================
PIPELINE MONITORING
==================================================================

Current

Console Logs

GitHub Email

Future

Pipeline Dashboard

Execution Time

Rows Processed

Feature Statistics

Model Accuracy

Recommendation Quality

Training Time

Failure Alerts

Slack Notifications

Health Monitoring

==================================================================
MLOPS ENHANCEMENTS
==================================================================

GitHub Actions

↓

Unit Tests

↓

Lint

↓

Security Scan

↓

Data Validation

↓

Model Training

↓

Model Evaluation

↓

Model Registration

↓

Artifact Storage

↓

Recommendation Generation

↓

Performance Monitoring

↓

Email Notification

↓

Slack Notification

==================================================================
LONG-TERM AI ROADMAP
==================================================================

Semantic Search

Vector Database

RAG Recommendations

LLM Shopping Assistant

Dynamic Pricing

Demand Forecasting

Inventory Forecasting

Customer Segmentation

Fraud Detection

Cross Selling

Upselling

Bundle Recommendation

Explainable AI

Real-Time Personalization

Voice Commerce

Visual Search

==================================================================
CURRENT vs FUTURE
==================================================================

Current

✓ Rule-Based
✓ Fixed Event Weights
✓ Top-K Ranking
✓ Scheduled Execution
✓ Simple Feature Engineering
✓ Database Upsert

Future

✓ AI Recommendation Models
✓ Learned Event Importance
✓ Advanced Feature Engineering
✓ Hybrid Recommendation Engine
✓ User & Product Embeddings
✓ Model Evaluation
✓ Continuous Retraining
✓ Real-Time Recommendations
✓ Feature Store
✓ MLOps
✓ Explainable AI
✓ Personalized User Experience

==============================================================
END OF DOCUMENT
==============================================================

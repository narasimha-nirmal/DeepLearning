# K-Means & KNN: Customer Personality Segmentation

Unsupervised and supervised learning applied to a real-world marketing dataset to segment customers and predict their characteristics.

## Problem

Given a dataset of 2,240 customers with 28 demographic and behavioral attributes, the goal is to:
1. **Segment customers** using clustering (K-Means, K-Prototypes)
2. **Classify customers** by education level using K-Nearest Neighbors

## What's Implemented

- **K-Means from scratch** — centroid initialization, assignment, and update steps
- **K-Prototypes clustering** — handles mixed categorical + numerical features
- **KNN classifier from scratch** — Euclidean distance-based majority voting
- **PCA** for 2D visualization of high-dimensional clusters
- **EDA** — distribution plots, correlation heatmaps, feature engineering

## Dataset

`marketing_campaign.csv` — customer personality data including income, spending habits, family structure, and campaign response history.

## Stack

Python · NumPy · Pandas · Scikit-learn · Matplotlib · Seaborn

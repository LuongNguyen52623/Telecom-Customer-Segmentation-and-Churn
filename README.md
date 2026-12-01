# Telecom Customer Segmentation and Churn

**Question:** Can a phone company group its customers by how they use their phones, and do those groups differ in how likely they are to leave (churn)?

## Data
- **Source:** [UCI Iranian Churn dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), loaded with `ucimlrepo`
- **Size:** 3,150 customers. One row is one customer.
- **Features used (5):** Call Failure, Seconds of Use, Frequency of use (calls), Frequency of SMS, Distinct Called Numbers
- **Outcome:** Churn (1 = left, 0 = stayed). Overall, 495 customers (15.7%) churned.

## Method
1. Built scikit-learn `Pipeline`s that scale the features (`StandardScaler`) and then cluster them.
2. Compared **KMeans** (k = 2, 3, 4), **DBSCAN** (eps = 0.5, 1.0, 1.5) and **hierarchical clustering** (n = 2, 3, 4) using silhouette score. Each was run twice: on usage only, and on usage plus churn (18 runs in total).
3. Profiled one result per method: group size, average usage and churn rate.
4. Trained a depth-3 **decision tree** to explain the KMeans k=3 groups with simple rules, using an 80/20 train/test split and a most-frequent baseline.

## Key findings
- **Three clear usage groups (KMeans, k=3):**

  | Group | Customers | Profile | Churn |
  |---|---|---|---|
  | Light Users | 1,954 | Low calls, texts and talk time | 24.8% |
  | Heavy Callers | 656 | About 156 calls and 11,000 seconds | 0.8% |
  | Texters | 540 | About 288 texts | 0.9% |

- **Churn is concentrated in light users.** This held across all three clustering methods.
- **The tree explains the groups.** It matched the KMeans groups for **97.3%** of test customers, against a **62.1%** baseline, using only 3 features: texts, calls and seconds of use.
- **Adding churn as a feature is misleading.** KMeans then simply split off all 495 churners (100% churn vs 0%) and broke up the Texters group. That is a consequence of giving the model the answer, not a finding about behaviour.

## Limits
- Silhouette measures how well separated the groups are, not how useful they are to a business.
- The tree reproduces labels that KMeans already assigned. It does not predict future churn.
- The data covers a single cohort from one Iranian telecom company, so the results may not generalise.

## Files
- Telecom_Clusteting_&_Classification.ipynb`: full analysis notebook

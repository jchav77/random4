# Senior Data Scientist — 30-Day Learning Course

Bank AI/ML Model Development • Credit Risk • Model Validation • Interview Preparation

|**Days** |**Theme**                       |**Outcome**                                                                                   |
|---------|--------------------------------|----------------------------------------------------------------------------------------------|
|**1-10** |Foundations                     |Classification, metrics, validation basics, logistic regression, decision trees, random forest|
|**11-20**|Advanced Models & Credit Risk   |Gradient boosting, XGBoost, clustering, model selection, PD/LGD/EAD, calibration, drift       |
|**21-30**|Governance & Interview Execution|Model risk, documentation, production readiness, resume stories, mock interviews, final packet|

*Print-ready study manual built from the finalized 30-day learning system.*

## Table of Contents

Right-click and update field to refresh the Table of Contents.

*Note: In Microsoft Word, right-click the table above and select “Update Field” to populate current page numbers before printing. A static day navigation table is also provided below.*

|**Day**|**Topic**                                       |**Primary Focus**                                                                                                      |
|-------|------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
|**1**  |What a Bank Data Scientist Actually Does        |Understand the role at a high level before diving into algorithms.                                                     |
|**2**  |Classification vs. Regression                   |Understand the two most common supervised learning problem types.                                                      |
|**3**  |Positive and Negative Classes                   |Understand what positive and negative mean in model evaluation.                                                        |
|**4**  |Confusion Matrix                                |Understand the foundation behind accuracy, precision, recall, and F1 score.                                            |
|**5**  |Accuracy, Precision, Recall, and F1             |Understand the most common classification metrics and when each one matters.                                           |
|**6**  |ROC-AUC vs. Precision-Recall                    |Understand the difference between model ranking performance and threshold-based business performance.                  |
|**7**  |Train/Test Split, Validation, and Data Leakage  |Understand how we test whether a model generalizes to unseen data.                                                     |
|**8**  |Logistic Regression                             |Understand the most important baseline model for regulated banking.                                                    |
|**9**  |Decision Trees                                  |Understand rule-based model logic and why trees are useful but risky.                                                  |
|**10** |Random Forest                                   |Understand how random forests improve on decision trees.                                                               |
|**11** |Gradient Boosting                               |Understand what gradient boosting does and why it often outperforms simpler models.                                    |
|**12** |XGBoost                                         |Understand XGBoost as a high-performance version of gradient boosting and know when it is worth using.                 |
|**13** |K-Means Clustering                              |Understand when clustering is useful and when it is not.                                                               |
|**14** |Hierarchical Clustering and DBSCAN              |Understand two alternatives to k-means and when they might be useful.                                                  |
|**15** |Model Selection and Tradeoffs                   |Learn how to choose the right model instead of chasing the most advanced model.                                        |
|**16** |Credit Risk Fundamentals                        |Understand the basic language of credit risk so you can connect your auto finance experience to bank model development.|
|**17** |PD, LGD, EAD, and Expected Loss                 |Understand the core credit-risk formula and how it connects to modeling.                                               |
|**18** |Scorecards, Risk Bands, and Business Cutoffs    |Understand how model scores become business decisions.                                                                 |
|**19** |Calibration, KS, Gini, and Lift                 |Understand the bank-friendly model performance concepts beyond accuracy and ROC-AUC.                                   |
|**20** |Out-of-Time Validation, Drift, and Monitoring   |Understand how models are tested and monitored after development.                                                      |
|**21** |Model Risk Management                           |Understand model risk management at a practical level.                                                                 |
|**22** |Model Lifecycle and Model Development Control   |Understand how a model moves from idea to controlled business use.                                                     |
|**23** |Model Documentation                             |Learn what belongs in a model document and how to speak about it in an interview.                                      |
|**24** |Independent Validation and Effective Challenge  |Understand what validation means in a bank and how it differs from simply checking model accuracy.                     |
|**25** |Production Readiness, Deployment, and Monitoring|Understand what it means for a model to be production-ready.                                                           |
|**26** |Resume Story Mapping                            |Turn your resume into interview stories.                                                                               |
|**27** |Technical Mock Interview                        |Practice high-probability technical questions.                                                                         |
|**28** |Behavioral Interview and Executive Communication|Prepare for the non-technical part of the interview.                                                                   |
|**29** |Weakness Repair and Interleaving                |Find and repair weak spots before final rehearsal.                                                                     |
|**30** |Final Interview Rehearsal                       |Put everything together.                                                                                               |

## Course Overview

This document converts the finalized 30-day learning system into a print-ready study manual. The course is designed for a Senior Data Scientist / Bank AI/ML Model Development role, with emphasis on bank data science, credit risk modeling, supervised and unsupervised machine learning, model evaluation, validation, Model Risk Management, model governance, interview storytelling, and resume project mapping.

The goal is not to become a textbook. The goal is to sound like a strong applied data scientist who can explain models, validation, risk, and business impact in a banking environment.

## The Learning System

> **Use this system every day**
> 
> - Prime: Before studying, connect the topic to the job.
> - Learn: Understand the core concept.
> - Encode: Rewrite it in your own words.
> - Reference: Save technical details without getting stuck in them.
> - Retrieve: Explain it out loud without notes.
> - Interleave: Compare it with related concepts.
> - Overlearn: Memorize the few things you must say fluently in an interview.

The key idea is that learning is not just repeating material. It is making the material relevant, organizing it, storing details separately, retrieving it from memory, testing it from different angles, and then overlearning only what matters most.

## Part 1: Days 1-10 — Foundations of Model Development, Classification, and Evaluation

## Day 1 — What a Bank Data Scientist Actually Does

> **Goal**
> 
> Understand the role at a high level before diving into algorithms.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> A senior data scientist in a bank is not just building models for fun. They are helping the business make better decisions using data, while making sure the model is explainable, validated, governed, and safe to use. The final product is not the model; the final product is a business decision supported by a model.

> **Prime**
> 
> How does this topic help me become more credible for a bank AI/ML model-development role? I need to understand the full model-development lifecycle so I can explain my work like someone who knows how analytics becomes a controlled, business-ready model.

### Learn

In a banking context, a model might answer questions like: Will this customer default? Which accounts are likely to cure? Which customers should receive early intervention? Which customers are likely to respond to outreach? Which vendors perform better? Which accounts are high risk from a compliance or operational perspective?

The basic model lifecycle is: define the business problem, define the target variable, gather the data, clean and prepare the data, engineer useful features, train one or more models, evaluate model performance, validate the model, document assumptions and limitations, deploy or operationalize the model, monitor performance over time, and retrain, recalibrate, or retire the model if needed.

For your interview, do not simply say, “I built a model.” Say: “I started by clarifying the business objective and target variable, then created a model-ready dataset, tested multiple modeling approaches, evaluated performance using relevant metrics, validated results against source-of-truth data, documented limitations, and translated the output into a business recommendation.”

> **Encode**
> 
> A model is a tool that uses historical data to estimate or predict something useful. In banking, a model has to be accurate enough to help the business, explainable enough for stakeholders, and controlled enough to satisfy risk and governance expectations.

> **Reference**
> 
> - Target variable
> - Feature
> - Training data
> - Test data
> - Validation
> - Model governance
> - Model monitoring
> - Concept drift
> - Model risk
> - Business rule
> - Production model

> **Retrieval Practice**
> 
> A bank data scientist does more than build models. They help define the business problem, prepare data, test modeling approaches, validate outputs, document assumptions, and make sure the model can be used responsibly in a regulated environment.

> **Interleaving Question**
> 
> What is the difference between a data analyst, data scientist, and MLOps engineer? A data analyst usually explains what happened and why. A data scientist builds models to predict, segment, or optimize future decisions. An MLOps engineer focuses on deploying, monitoring, scaling, and maintaining those models in production.

> **Overlearning Statement**
> 
> The model is not the product. The business decision supported by the model is the product.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 2 — Classification vs. Regression

> **Goal**
> 
> Understand the two most common supervised learning problem types.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Many interview answers start with identifying whether the problem is a classification problem or a regression problem.

> **Prime**
> 
> Am I trying to predict a category or a number?

### Learn

Classification predicts a category. Examples include default or no default, fraud or not fraud, responds to campaign or does not respond, high risk / medium risk / low risk, and self-retrieves vehicle or does not self-retrieve.

Regression predicts a number. Examples include expected loss amount, recovery amount, days until payment, loan balance after 90 days, and estimated lien loss.

For default prediction, you are usually doing classification because the target is default: yes or no. Even if the model produces a probability such as 27% probability of default, the underlying target is still a yes/no outcome.

> **Encode**
> 
> Classification predicts a category. Regression predicts a number. In banking, classification is used for default/no-default, fraud/not-fraud, high-risk/low-risk, or campaign response. Regression is used when the business needs an estimated amount, such as expected loss, recovery amount, or time to payment.

> **Reference**
> 
> - Classification models: logistic regression, decision tree classifier, random forest classifier, XGBoost classifier, support vector classifier
> - Regression models: linear regression, decision tree regressor, random forest regressor, XGBoost regressor, ridge/lasso regression

> **Retrieval Practice**
> 
> If I’m predicting whether a customer defaults, that is classification. If I’m predicting how much the bank may lose, that is regression. The first predicts a category; the second predicts a number.

> **Interleaving Question**
> 
> Could the same business problem use both classification and regression? Yes. For credit loss, I might use classification to predict whether a customer defaults, and regression to estimate how much loss occurs if they do default.

> **Overlearning Statement**
> 
> Classification answers “which category?” Regression answers “how much?”

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 3 — Positive and Negative Classes

> **Goal**
> 
> Understand what positive and negative mean in model evaluation.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> The positive class is not always good. It is simply the event the model is trying to detect.

> **Prime**
> 
> What is the event I care about? That event is usually the positive class.

### Learn

In a default model: positive = default and negative = no default. In a fraud model: positive = fraud and negative = not fraud. In a customer-response model: positive = customer responds and negative = customer does not respond. In a repossession self-retrieval model: positive = customer self-retrieves and negative = customer does not self-retrieve.

Two things happen in classification evaluation: the model makes a prediction, and the test data contains the actual outcome. You compare prediction to reality, and that comparison creates the confusion matrix.

> **Encode**
> 
> The positive class is the event I care about detecting. In a default model, default is usually positive. The negative class is the opposite outcome. Model evaluation compares what the model predicted against what actually happened in the test data.

> **Reference**
> 
> - Actual positive
> - Actual negative
> - Predicted positive
> - Predicted negative
> - True positive
> - False positive
> - True negative
> - False negative

> **Retrieval Practice**
> 
> If default is the event I care about, then default is the positive class. If the model predicts default and the customer actually defaults, that is a true positive. If the model predicts default but the customer does not default, that is a false positive.

> **Interleaving Question**
> 
> Is positive always bad? No. Positive just means the event of interest. In fraud or default, positive is bad. In marketing response, positive may be good.

> **Overlearning Statement**
> 
> Positive does not mean good. Positive means the event the model is trying to detect.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 4 — Confusion Matrix

> **Goal**
> 
> Understand the foundation behind accuracy, precision, recall, and F1 score.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> If you understand the confusion matrix, most classification metrics become much easier.

> **Prime**
> 
> How do I know whether my model’s predictions matched reality?

### Learn

A true positive means the model predicted positive and the actual outcome was positive. In default prediction: predicted default, actual default.

A false positive means the model predicted positive but the actual outcome was negative. In default prediction: predicted default, actual no default. This can create unnecessary operational action.

A true negative means the model predicted negative and the actual outcome was negative. In default prediction: predicted no default, actual no default.

A false negative means the model predicted negative but the actual outcome was positive. In default prediction: predicted no default, actual default. This is often dangerous in risk modeling because the bank missed the risky account.

Formulas: accuracy = correct predictions / all predictions; precision = true positives / predicted positives; recall = true positives / actual positives; F1 = harmonic mean of precision and recall.

|**Outcome**   |**Meaning**                  |**Default example**                    |
|--------------|-----------------------------|---------------------------------------|
|True Positive |Correctly predicted event    |Predicted default, actual default      |
|False Positive|Incorrectly predicted event  |Predicted default, actual no default   |
|True Negative |Correctly predicted non-event|Predicted no default, actual no default|
|False Negative|Missed the event             |Predicted no default, actual default   |


> **Encode**
> 
> A confusion matrix compares predicted outcomes to actual outcomes. It shows where the model was right and where it was wrong. In banking, the cost of each mistake matters. A false positive may waste resources or create customer friction. A false negative may miss a real risk.

> **Reference**
> 
> - True Positive: predicted default, actual default
> - False Positive: predicted default, actual no default
> - True Negative: predicted no default, actual no default
> - False Negative: predicted no default, actual default

> **Retrieval Practice**
> 
> A false positive means the model flagged someone as risky who was not actually risky. A false negative means the model missed someone who actually became risky. In banking, the cost of those two errors may be very different.

> **Interleaving Question**
> 
> Which is worse in default prediction: false positive or false negative? It depends on the business use case. If the model is used for early outreach, a false positive may waste resources. But a false negative may be worse because the bank misses a customer who actually defaults. The right balance depends on risk appetite, operational capacity, and customer impact.

> **Overlearning Statement**
> 
> False positive means false alarm. False negative means missed event.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 5 — Accuracy, Precision, Recall, and F1

> **Goal**
> 
> Understand the most common classification metrics and when each one matters.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> The metric you prioritize depends on what type of mistake is most expensive.

> **Prime**
> 
> What type of mistake is most expensive?

### Learn

Accuracy tells you what percentage of all predictions the model got right. It is simple, but dangerous when the data is imbalanced. If only 5% of customers default, a dumb model could predict “no default” for everyone and still be 95% accurate. That sounds good but is useless.

Precision tells you: of everyone the model flagged as positive, how many were actually positive? In default prediction: of all customers the model flagged as likely to default, how many actually defaulted? High precision means fewer false alarms and matters when false positives are costly.

Recall tells you: of all the actual positive cases, how many did the model catch? In default prediction: of all customers who actually defaulted, how many did the model successfully identify? High recall means fewer missed risky customers and matters when false negatives are costly.

F1 balances precision and recall. Use F1 when you care about both false positives and false negatives and need a single comparison metric.

> **Encode**
> 
> Accuracy measures total correctness, but it can be misleading when the event is rare. Precision measures how trustworthy positive predictions are. Recall measures how many actual positives the model catches. F1 balances precision and recall.

> **Reference**
> 
> - Precision = TP / (TP + FP)
> - Recall = TP / (TP + FN)
> - F1 = 2 × precision × recall / (precision + recall)

> **Retrieval Practice**
> 
> In a default model, precision tells me how many flagged customers actually default. Recall tells me how many actual defaulters I caught. If defaults are rare, I should not rely only on accuracy because it may hide poor performance on the event I care about.

> **Interleaving Question**
> 
> If operations can only handle 1,000 accounts, should I optimize for recall or precision? I would care heavily about precision because operational capacity is limited. I want the 1,000 flagged accounts to contain as many true high-risk customers as possible. But I would still monitor recall to understand how many risky customers I am missing.

> **Overlearning Statement**
> 
> Precision is about trust in the flags. Recall is about catching the event.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 6 — ROC-AUC vs. Precision-Recall

> **Goal**
> 
> Understand the difference between model ranking performance and threshold-based business performance.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> This is one of the most important interview concepts because ROC-AUC helps compare model discrimination, while precision and recall help decide operational action.

> **Prime**
> 
> Am I evaluating how well the model ranks risk, or how well it performs at a specific cutoff?

### Learn

ROC-AUC measures how well the model separates positives from negatives across all thresholds. Plain English: if I randomly pick one customer who defaulted and one who did not, how often does the model assign a higher risk score to the customer who defaulted?

ROC-AUC is useful because it evaluates ranking ability independent of a single threshold. A model with strong ROC-AUC is good at ranking risky customers above less risky customers.

Precision and recall depend on a chosen threshold. A model may give a customer a 0.72 probability of default, but the business still needs a threshold to decide whether to flag that customer.

ROC-AUC helps compare model ranking ability. Precision and recall help decide business action. In a bank, business action matters more than a pretty metric.

> **Encode**
> 
> ROC-AUC tells me how well the model ranks positives above negatives across thresholds. Precision and recall tell me how well the model performs after I choose a threshold. ROC-AUC helps choose the model. Precision and recall help choose the operating point.

> **Reference**
> 
> - ROC curve
> - True positive rate
> - False positive rate
> - Threshold
> - Precision-recall curve
> - Class imbalance

> **Retrieval Practice**
> 
> ROC-AUC is useful for comparing models because it measures ranking ability across thresholds. But once the business chooses a threshold, I need precision and recall to understand real-world performance. If USAA can only intervene on a certain number of accounts, I need to know how many flagged accounts are truly risky and how many risky accounts I am catching.

> **Interleaving Question**
> 
> Can a model have good ROC-AUC but poor precision? Yes. Especially when the positive class is rare. The model may rank positives reasonably well overall, but at a chosen threshold, many predicted positives may still be false positives.

> **Overlearning Statement**
> 
> ROC-AUC evaluates ranking. Precision and recall evaluate action at a threshold.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 7 — Train/Test Split, Validation, and Data Leakage

> **Goal**
> 
> Understand how we test whether a model generalizes to unseen data.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Validation answers the question: did the model learn a real pattern or just memorize the past?

> **Prime**
> 
> How do I know the model learned a real pattern instead of memorizing the past?

### Learn

Train/test split divides historical data into training data, used to build the model, and test data, used to evaluate the model on unseen examples. A common split is 80/20, but in banking you may also use time-based splits.

A time-based split might train on January through September and test on October through December. This is often more realistic because production data comes from the future.

Sometimes you use training, validation, and test sets. The validation set helps tune model settings. The test set gives the final unbiased performance check.

Cross-validation repeatedly splits the data into different folds to get a more stable performance estimate. Out-of-time validation tests the model on a later time period and is especially important because customer behavior changes over time.

Data leakage happens when the model uses information that would not have been available at prediction time. If you are predicting default in the next 90 days, you cannot include collection activity that only happened after default.

> **Encode**
> 
> Validation checks whether a model generalizes to new data. Train/test split gives the model unseen data. Cross-validation gives a more stable performance estimate. Out-of-time validation tests future-like performance. Data leakage happens when the model uses information it would not actually know at prediction time.

> **Reference**
> 
> - Train/test split
> - Validation set
> - Cross-validation
> - Out-of-time validation
> - Leakage
> - Target leakage
> - Temporal leakage
> - Feature availability

> **Retrieval Practice**
> 
> For a default model, I would be careful to only use information available before the prediction date. If I accidentally include post-default behavior, the model may appear highly accurate but would not work in production.

> **Interleaving Question**
> 
> Why might a random split be weaker than an out-of-time split in banking? A random split mixes time periods together, so the test data may look too similar to training data. An out-of-time split better simulates future performance because it tests the model on a later period.

> **Overlearning Statement**
> 
> Data leakage is when the model cheats by using information it would not have at prediction time.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 8 — Logistic Regression

> **Goal**
> 
> Understand the most important baseline model for regulated banking.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Banks still use logistic regression because it is explainable, stable, probability-based, and easier to document.

> **Prime**
> 
> Why do banks still use logistic regression when more advanced models exist?

### Learn

Logistic regression is used for binary classification. It predicts the probability of an event: probability of default, probability of fraud, probability of customer response, probability of cure, probability of repossession risk, or probability of self-retrieval.

The output is a probability between 0 and 1. If the model says Customer A has a 0.78 probability of default, the business still chooses a threshold. If the threshold is 0.50, Customer A is flagged. If the threshold is 0.80, Customer A is not flagged.

Logistic regression matters in banking because it is easier to explain. You can explain which features increase or decrease risk. Higher DPD increases default probability; recent successful payments may decrease default probability; higher balance may increase loss exposure; recent contact may reduce risk.

Strengths: interpretable, fast, good baseline, produces probabilities, easier to validate and document, works well for linear relationships. Weaknesses: may miss complex nonlinear patterns, sensitive to poor feature design, needs careful handling of correlated features, and may underperform compared to tree-based models.

> **Encode**
> 
> Logistic regression predicts the probability of a yes/no event. In banking, it is useful because it is explainable and produces probabilities that can be turned into risk scores or business decisions.

> **Reference**
> 
> - Log odds
> - Odds ratio
> - Coefficients
> - Regularization
> - Sigmoid function
> - Threshold
> - Calibration

> **Retrieval Practice**
> 
> I would use logistic regression when the target is binary and interpretability matters. For a default model, it gives a probability that a customer will default, and the business can choose a threshold based on risk appetite and operational capacity.

> **Interleaving Question**
> 
> Why use logistic regression instead of XGBoost? Logistic regression may be preferred when interpretability, documentation, and regulatory defensibility matter more than marginal improvement in predictive performance. XGBoost may perform better, but it requires stronger explainability, validation, and monitoring.

> **Overlearning Statement**
> 
> Logistic regression predicts probability. The threshold turns probability into a decision.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 9 — Decision Trees

> **Goal**
> 
> Understand rule-based model logic and why trees are useful but risky.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Decision trees are useful when you want a model that looks like business decision logic.

> **Prime**
> 
> How can I create a model that looks like business decision logic?

### Learn

A decision tree splits data into branches based on feature values. For example, it might split on DPD greater than 30, then prior missed payments greater than 2, then recent contact made, eventually reaching a prediction.

Decision trees are useful because they are easy to explain. You can show a stakeholder that accounts with high DPD, low recent payment activity, and no contact history are more likely to default.

A single decision tree can overfit. It can create overly specific rules that fit the training data but do not generalize to future customers. Small data changes can also create a different tree.

Strengths: easy to explain, handles nonlinear relationships, captures interactions, useful for business-rule discovery, good for segmentation logic. Weaknesses: can overfit, can be unstable, and usually weaker than ensembles like random forest or XGBoost.

> **Encode**
> 
> A decision tree predicts by splitting the data into branches based on feature values. It is useful because the logic is easy to explain, but it can overfit if the tree becomes too complex.

> **Reference**
> 
> - Root node
> - Split
> - Leaf node
> - Gini impurity
> - Entropy
> - Max depth
> - Minimum samples per leaf
> - Pruning

> **Retrieval Practice**
> 
> A decision tree is useful when I want transparent decision logic. For example, it can show how DPD, payment history, and contact behavior split customers into different risk groups. But I would control tree depth and validate performance because a single tree can overfit.

> **Interleaving Question**
> 
> When would I use a decision tree instead of logistic regression? I would use a decision tree when I expect nonlinear rules or interactions and need a simple visual explanation. I would use logistic regression when I want a cleaner probability model with more stable interpretation.

> **Overlearning Statement**
> 
> Decision trees are explainable but prone to overfitting.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 10 — Random Forest

> **Goal**
> 
> Understand how random forests improve on decision trees.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Random forest reduces the weakness of one decision tree by using many trees and combining their predictions.

> **Prime**
> 
> How do I reduce the weakness of one decision tree?

### Learn

A random forest is an ensemble of decision trees. Instead of building one tree, the model builds many trees. Each tree sees a slightly different sample of data and a different subset of features. For classification, the trees vote; for regression, the trees average.

One decision tree may be unstable. Many trees together tend to be more stable, reducing overfitting and improving generalization.

In default prediction, one tree may rely heavily on DPD, another may focus on payment history, another may focus on loan age and balance, and another may focus on contact behavior. The forest combines all of those patterns into a stronger prediction.

Random forest can help identify useful features, such as DPD, prior missed payments, recent payment amount, loan age, balance, contact history, and prior delinquency count. Be careful: feature importance does not always mean causation.

Strengths: strong predictive performance, handles nonlinear patterns, less overfitting than one tree, good baseline, gives feature importance. Weaknesses: less interpretable than one tree, can be harder to document than logistic regression, probabilities may need calibration, feature importance can be misleading if features are correlated.

> **Encode**
> 
> Random forest builds many decision trees and combines their predictions. It is usually stronger and more stable than a single decision tree. It is useful for prediction and feature importance, but less directly interpretable than logistic regression or one decision tree.

> **Reference**
> 
> - Ensemble
> - Bagging
> - Bootstrap sample
> - Feature randomness
> - Majority vote
> - Feature importance
> - Out-of-bag error
> - Correlated features

> **Retrieval Practice**
> 
> I would use random forest as a strong baseline when I need better predictive power than logistic regression or a single tree. It handles nonlinear relationships well and provides feature importance, but I would still validate it carefully and consider explainability if the model is used in a regulated decision process.

> **Interleaving Question**
> 
> When would I use random forest instead of XGBoost? Random forest is often easier to set up and tune, gives strong baseline performance, and is less sensitive to hyperparameters. XGBoost may produce better accuracy, but it usually requires more tuning, stronger validation, and more explainability work.

> **Overlearning Statement**
> 
> Random forest is many decision trees working together to create a more stable prediction.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Part 2: Days 11-20 — Advanced Model Selection, Credit Risk, Validation, and Monitoring

## Day 11 — Gradient Boosting

> **Goal**
> 
> Understand what gradient boosting does and why it often outperforms simpler models.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand what gradient boosting does and why it often outperforms simpler models.

> **Prime**
> 
> Why would I need a more powerful model than logistic regression or random forest?

### Learn

Gradient boosting is an ensemble method made from multiple smaller models, usually many shallow decision trees. Each new tree focuses on the errors left behind by the previous trees.

It is looking for patterns in the model’s errors: where did the previous model under-predict or over-predict, and what patterns explain those mistakes?

For default prediction, a simple model may learn that high DPD means higher risk, while gradient boosting may learn that high DPD plus no recent contact plus high balance plus prior broken payment arrangement plus certain loan age means much higher risk.

Strengths: handles nonlinear relationships, captures interactions, often improves accuracy, works well on structured/tabular data, can outperform logistic regression and random forest. Weaknesses: more complex, easier to overfit if not tuned carefully, less interpretable, requires more validation and stronger documentation.

> **Encode**
> 
> Gradient boosting builds models sequentially. Each new tree focuses on correcting the errors from the prior trees. This can produce strong predictive performance, especially when the data has nonlinear patterns and feature interactions.

> **Reference**
> 
> - Ensemble
> - Weak learner
> - Sequential learning
> - Residual error
> - Learning rate
> - Number of estimators
> - Max depth
> - Overfitting
> - Regularization
> - Feature interaction

> **Retrieval Practice**
> 
> Gradient boosting is useful when simpler models are not capturing enough signal. It builds a sequence of small trees, where each tree tries to correct the mistakes of the previous trees. It can be very accurate, but in banking I would need to validate it carefully and explain why the added complexity is worth it.

> **Interleaving Question**
> 
> How is gradient boosting different from random forest? Random forest builds many trees independently and averages or votes across them. Gradient boosting builds trees sequentially, with each tree trying to improve on the prior model’s errors.

> **Overlearning Statement**
> 
> Random forest builds trees independently. Gradient boosting builds trees sequentially to correct prior errors.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 12 — XGBoost

> **Goal**
> 
> Understand XGBoost as a high-performance version of gradient boosting and know when it is worth using.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand XGBoost as a high-performance version of gradient boosting and know when it is worth using.

> **Prime**
> 
> When would I choose XGBoost in a bank model-development project?

### Learn

XGBoost stands for Extreme Gradient Boosting. It uses the same general idea as gradient boosting: build trees sequentially, with each tree correcting prior errors.

XGBoost improves the process with better speed, stronger regularization, better handling of missing values, more control over overfitting, efficient training, and strong performance on structured/tabular datasets.

For a delinquency model, you might compare logistic regression, random forest, and XGBoost. Logistic regression may be easiest to explain; random forest may capture nonlinear patterns; XGBoost may have the strongest ROC-AUC or lift in the highest-risk decile.

The best model is not automatically the one with the highest metric. Ask whether the performance gain is worth the added complexity. If XGBoost materially improves risk detection and can be explained with SHAP, partial dependence, feature importance, and strong documentation, it may be worth it.

> **Encode**
> 
> XGBoost is an optimized gradient boosting algorithm. It builds trees sequentially to correct errors and includes tools to improve speed, regularization, and performance. It is powerful for tabular data, but in banking it requires careful validation, explainability, and governance.

> **Reference**
> 
> - XGBoost
> - Learning rate
> - Max depth
> - Number of estimators
> - Subsample
> - Regularization
> - SHAP
> - Feature importance
> - Hyperparameter tuning
> - Early stopping

> **Retrieval Practice**
> 
> I would use XGBoost when I need strong predictive performance on structured data and the business case justifies the added complexity. I would compare it against logistic regression and random forest, then evaluate not only ROC-AUC, but also precision, recall, calibration, stability, explainability, and model-risk requirements.

> **Interleaving Question**
> 
> If XGBoost has better ROC-AUC than logistic regression, why might the bank still choose logistic regression? Because the bank may prioritize interpretability, stability, documentation, and regulatory defensibility.

> **Overlearning Statement**
> 
> XGBoost may win on performance, but logistic regression may win on explainability and governance.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 13 — K-Means Clustering

> **Goal**
> 
> Understand when clustering is useful and when it is not.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand when clustering is useful and when it is not.

> **Prime**
> 
> Am I predicting a known outcome, or am I trying to discover hidden customer groups?

### Learn

K-means is an unsupervised learning algorithm. Unsupervised means the model does not use a target variable like default/no-default. It groups similar records together based on their features.

Example features include days past due, balance, loan age, number of contacts, prior payment behavior, recovery percentage, RPC rate, payment rate, prior delinquency count, state, and vehicle status.

K is the number of clusters you choose. If K = 3, the model creates 3 groups. If K = 5, the model creates 5 groups. The model does not know the right number of groups; you choose K using business judgment and evaluation methods.

K-means might produce groups like low DPD consistent payers, moderate DPD recent contact likely to cure, high DPD low contact high risk, high balance inconsistent payments high loss exposure, or low balance late-stage delinquency low recovery value.

K-means depends heavily on feature scaling. If balance ranges from $0 to $80,000 and RPC rate ranges from 0 to 1, balance can overpower everything if the data is not scaled.

> **Encode**
> 
> K-means is used for segmentation, not direct prediction. It groups customers based on similarity when there is no target variable. The value comes from interpreting and profiling the clusters so the business can act on them.

> **Reference**
> 
> - Unsupervised learning
> - Cluster
> - Centroid
> - K
> - Scaling
> - Standardization
> - Elbow method
> - Silhouette score
> - Cluster profiling
> - Segment interpretation

> **Retrieval Practice**
> 
> I would use k-means when I do not have a specific target outcome and want to discover natural customer groups. But if the business wants to predict default, I would use a supervised model like logistic regression, random forest, or XGBoost.

> **Interleaving Question**
> 
> How could clustering support a supervised model? Clustering can help me understand customer segments before modeling. I may use the cluster labels as an additional feature in a supervised model, or use clusters to create different strategies by segment.

> **Overlearning Statement**
> 
> K-means is for segmentation. Classification is for predicting known outcomes.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 14 — Hierarchical Clustering and DBSCAN

> **Goal**
> 
> Understand two alternatives to k-means and when they might be useful.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand two alternatives to k-means and when they might be useful.

> **Prime**
> 
> What if k-means is too rigid or the customer groups are not clean round clusters?

### Learn

Hierarchical clustering creates a tree-like structure of clusters. Instead of forcing you to pick K immediately, it shows how individual records can be grouped into larger and larger clusters. The output is often visualized as a dendrogram.

In banking, hierarchical clustering can show customer behavior at different levels: low risk, medium risk, high risk, and more detailed groups such as temporarily delinquent, contactable, low contact, or high exposure.

DBSCAN groups points based on density. It can identify dense groups, odd/outlier points, and irregularly shaped clusters. This is different from k-means, which prefers more rounded clusters.

K-means is best when you want simple segmentation and can choose K. Hierarchical clustering is best when you want nested group discovery. DBSCAN is best when you suspect irregular cluster shapes or care about outliers.

> **Encode**
> 
> Hierarchical clustering builds nested groups and helps explore structure at different levels. DBSCAN finds dense groups and can identify outliers. K-means is simpler and easier to explain, but it assumes cleaner cluster shapes and requires choosing K.

> **Reference**
> 
> - Dendrogram
> - Agglomerative clustering
> - Distance metric
> - Density
> - Epsilon
> - Minimum samples
> - Noise points
> - Outliers

> **Retrieval Practice**
> 
> K-means is usually my first simple clustering option. If I want to understand nested customer groups, I may consider hierarchical clustering. If I care about unusual patterns or outliers, DBSCAN may be useful. In a business setting, I would choose the clustering method based on interpretability and whether the segments produce actionable decisions.

> **Interleaving Question**
> 
> Would I use DBSCAN for default prediction? Not as the main predictive model. DBSCAN is unsupervised, so it is better for finding unusual groups or outliers. For default prediction, I would use supervised classification.

> **Overlearning Statement**
> 
> K-means finds simple segments. Hierarchical clustering shows nested structure. DBSCAN finds dense groups and outliers.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 15 — Model Selection and Tradeoffs

> **Goal**
> 
> Learn how to choose the right model instead of chasing the most advanced model.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Learn how to choose the right model instead of chasing the most advanced model.

> **Prime**
> 
> What does the business need the model to do?

### Learn

Model selection starts with the business objective. What decision will the model support: approve/deny, prioritize outreach, identify high-risk accounts, segment customers, estimate loss, allocate resources, or validate a vendor?

The target variable determines whether you need classification, regression, or clustering. Default/no-default, payment/no-payment, recovery amount, customer response, account segment, and loss amount are different modeling problems.

Interpretability matters more when the model affects customers, supports regulated decisions, is reviewed by risk partners, must be documented, or must be monitored over time.

Performance still matters, but you should compare models using ROC-AUC, precision, recall, F1, KS, Gini, lift, calibration, and stability rather than a single metric.

More complex models may require more documentation, validation, monitoring, explainability, and control partner review. That does not mean you avoid complex models; it means you justify them.

> **Encode**
> 
> Model selection is not about choosing the most advanced algorithm. It is about matching the model to the business objective, target variable, data quality, performance needs, interpretability requirements, and governance burden.

> **Reference**
> 
> - Baseline model
> - Champion/challenger
> - Interpretability
> - Complexity
> - Calibration
> - Stability
> - Governance burden
> - Business use case
> - Threshold
> - Operational capacity

> **Retrieval Practice**
> 
> I would start with a clear business objective and target variable, then build a simple baseline such as logistic regression. I would compare it against stronger models like random forest or XGBoost. I would not choose the final model on ROC-AUC alone. I would also look at precision, recall, calibration, stability, interpretability, and whether the model can be documented and governed appropriately.

> **Interleaving Question**
> 
> When should I not use the most accurate model? When the performance gain is small but the complexity creates documentation, validation, monitoring, or explainability problems.

> **Overlearning Statement**
> 
> The best model is not always the most accurate model. It is the model that performs well enough, can be explained, can be validated, and can be used safely.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 16 — Credit Risk Fundamentals

> **Goal**
> 
> Understand the basic language of credit risk so you can connect your auto finance experience to bank model development.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand the basic language of credit risk so you can connect your auto finance experience to bank model development.

> **Prime**
> 
> What risk is the bank trying to estimate, reduce, price, or manage?

### Learn

Credit risk is the possibility that the borrower fails to meet their repayment obligation. A model may help answer who is likely to become delinquent, default, cure, generate loss, respond to intervention, or require prioritization.

Delinquency means the borrower is late on payments. Common buckets include current, 1–29 DPD, 30–59 DPD, 60–89 DPD, and 90+ DPD. DPD means days past due.

Default is more severe than delinquency. The exact definition depends on institution, product, and policy. Modeling must define what counts as default: 90+ days past due, charge-off, bankruptcy, repossession, contractual default, or internal risk definition.

Cure means a customer moves from delinquent back to current or performing. Charge-off means the lender recognizes the debt is unlikely to be fully collected. Recovery is money or value recovered after default, repossession, sale, settlement, or collection activity.

Lien loss can happen when the lender loses the ability to recover collateral value because of title/lien issues, impound sale, documentation failure, or process breakdown.

> **Encode**
> 
> Credit risk is the risk that a borrower fails to repay as agreed. In auto finance, this shows up through delinquency, default, repossession, charge-off, recovery, cure behavior, and lien loss. A strong model starts by clearly defining the event being predicted.

> **Reference**
> 
> - Credit risk
> - Delinquency
> - DPD
> - Default
> - Cure
> - Charge-off
> - Recovery
> - Loss
> - Lien loss
> - Roll rate
> - Vintage
> - Exposure

> **Retrieval Practice**
> 
> Before building a credit-risk model, I would define the event clearly. Predicting 30-day delinquency is different from predicting 90-day default, charge-off, repossession, or loss amount. The target definition drives the data, features, validation, and business use.

> **Interleaving Question**
> 
> How is predicting default different from predicting recovery? Default prediction estimates whether the borrower will fail to meet repayment obligations. Recovery prediction estimates how much value may be recovered after default or repossession.

> **Overlearning Statement**
> 
> The first step in credit-risk modeling is defining the target event.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 17 — PD, LGD, EAD, and Expected Loss

> **Goal**
> 
> Understand the core credit-risk formula and how it connects to modeling.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand the core credit-risk formula and how it connects to modeling.

> **Prime**
> 
> How does a bank estimate expected credit loss?

### Learn

Expected credit loss asks three questions: what is the probability the borrower defaults, if they default how much will the bank lose, and how much exposure does the bank have at the time of default? Those map to PD × LGD × EAD = Expected Loss.

PD, or Probability of Default, estimates the likelihood that a borrower will default during a defined time window. PD depends on the definition of default and the time horizon. A 30-day delinquency PD is not the same as a 12-month default PD.

LGD, or Loss Given Default, estimates the percentage of exposure the bank loses if default occurs. In auto finance, LGD may be influenced by collateral value, vehicle condition, repossession cost, auction value, deficiency balance, state rules, lien status, time to recovery, bankruptcy, and impound fees.

EAD, or Exposure at Default, estimates how much the borrower owes at the time of default.

Example: PD = 10%, LGD = 40%, EAD = $20,000. Expected Loss = 0.10 × 0.40 × $20,000 = $800. This is expected loss, not guaranteed loss.

A customer with lower default probability can still create higher expected loss if exposure and loss severity are high.

> **Encode**
> 
> PD estimates the chance of default. LGD estimates the loss severity if default occurs. EAD estimates the exposure at the time of default. Expected loss combines all three and helps the bank estimate portfolio risk and prioritize action.

> **Reference**
> 
> - PD
> - LGD
> - EAD
> - Expected loss
> - Default horizon
> - Loss severity
> - Exposure
> - Collateral value
> - Recovery rate
> - Stress testing

> **Retrieval Practice**
> 
> Expected loss equals probability of default times loss given default times exposure at default. A customer with a lower probability of default can still have higher expected loss if the exposure and loss severity are large.

> **Interleaving Question**
> 
> Why is PD alone not enough? PD tells me likelihood, but not severity. For business prioritization, expected loss is often more useful than PD alone.

> **Overlearning Statement**
> 
> PD is likelihood. LGD is severity. EAD is exposure. Expected loss combines all three.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 18 — Scorecards, Risk Bands, and Business Cutoffs

> **Goal**
> 
> Understand how model scores become business decisions.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand how model scores become business decisions.

> **Prime**
> 
> How does a probability become an operational decision?

### Learn

A model may say Customer A has a 22% probability of default, but the bank still has to decide what to do with that probability: call the customer, offer hardship options, route to a specialist, change monitoring, require manual review, or do nothing.

A model score is usually a probability or risk score, such as 0.03 low default risk, 0.18 moderate risk, 0.44 high risk, or 0.72 severe risk.

Risk bands group scores into categories. Example: 0–5% low risk normal monitoring, 5–15% moderate risk light outreach, 15–30% high risk prioritized outreach, 30%+ severe risk specialist review.

A scorecard is an interpretable scoring system that assigns points based on risk factors. For example: DPD 30+ = +40 risk points, prior missed payments = +25, recent successful payment = -20, high balance = +15, active contact = -10.

A cutoff is the score threshold where action changes. It should consider risk appetite, operational capacity, cost of intervention, cost of missed defaults, customer experience, compliance constraints, and model performance by threshold.

Lower thresholds generally increase recall but add false positives and workload. Higher thresholds may improve precision but miss more actual risky customers.

> **Encode**
> 
> Model scores become useful only when translated into risk bands, thresholds, or operational actions. A cutoff should reflect performance metrics, business capacity, risk appetite, customer impact, and governance requirements.

> **Reference**
> 
> - Scorecard
> - Risk score
> - Risk band
> - Threshold
> - Cutoff
> - Decile
> - Rank ordering
> - Operational capacity
> - Champion/challenger
> - Policy overlay

> **Retrieval Practice**
> 
> The model score is not the final decision. The business still needs thresholds and risk bands. I would choose those based on precision, recall, lift, operational capacity, cost of false positives, cost of false negatives, and risk appetite.

> **Interleaving Question**
> 
> How does this connect to precision and recall? Lowering the cutoff usually increases recall because I catch more risky customers, but precision may fall because I also flag more false positives.

> **Overlearning Statement**
> 
> A model score becomes useful only when it is connected to a business action.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 19 — Calibration, KS, Gini, and Lift

> **Goal**
> 
> Understand the bank-friendly model performance concepts beyond accuracy and ROC-AUC.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand the bank-friendly model performance concepts beyond accuracy and ROC-AUC.

> **Prime**
> 
> Does my model rank risk well, estimate probabilities accurately, and concentrate risk where the business can act?

### Learn

Calibration answers: are the predicted probabilities close to reality? If a model assigns 1,000 customers a 20% default probability, roughly 200 should default if the model is well calibrated.

A model can rank customers well but still have poorly calibrated probabilities. Calibration matters when scores are used for expected loss, pricing, loss forecasting, risk bands, strategy assignment, or customer-level risk estimates.

KS, or Kolmogorov-Smirnov statistic, measures how well the model separates good accounts from bad accounts. Plain English: how far apart are the distributions of scores for defaulters and non-defaulters?

Gini is related to ROC-AUC: Gini = 2 × AUC − 1. If AUC = 0.75, Gini = 0.50. It is another way to express model discrimination.

Lift tells you how much better the model is than random selection. If the overall default rate is 5% and the top-risk decile default rate is 20%, lift = 4x. Lift is useful when the business can only act on a small group.

> **Encode**
> 
> Calibration checks whether predicted probabilities match actual outcomes. KS measures separation between positives and negatives. Gini is related to AUC and measures discrimination. Lift shows how much better the model is than random targeting in a selected group.

> **Reference**
> 
> - Calibration plot
> - Reliability curve
> - Brier score
> - KS statistic
> - Gini coefficient
> - Lift chart
> - Decile analysis
> - Rank ordering
> - Discrimination
> - Probability accuracy

> **Retrieval Practice**
> 
> I would not evaluate a bank model on accuracy alone. I would look at discrimination metrics like ROC-AUC, KS, and Gini; operational metrics like precision, recall, and lift; and probability quality through calibration. The right metric depends on how the model will be used.

> **Interleaving Question**
> 
> What is the difference between discrimination and calibration? Discrimination asks whether the model ranks risky customers above less risky customers. Calibration asks whether predicted probabilities match actual observed rates.

> **Overlearning Statement**
> 
> Calibration tells me whether probabilities are accurate. KS tells me how well the model separates good and bad outcomes. Gini is a discrimination measure related to AUC. Lift tells me how much better the model is than random targeting.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 20 — Out-of-Time Validation, Drift, and Monitoring

> **Goal**
> 
> Understand how models are tested and monitored after development.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand how models are tested and monitored after development.

> **Prime**
> 
> How do I know the model will still work after it leaves the development environment?

### Learn

Out-of-time validation tests a model on a later time period than the training data, such as training on January through September and validating on October through December. This is more realistic because production data comes from the future.

A random split can be misleading because it mixes time periods together, making the test set too similar to training data. Banking behavior changes due to economy, interest rates, inflation, unemployment, policy changes, servicing strategy changes, seasonality, regulatory changes, and portfolio composition changes.

Feature drift happens when input variables change. Concept drift happens when the relationship between features and outcome changes. Population drift happens when the group being scored changes.

Monitor input data quality, missing values, feature distributions, score distributions, approval/rejection rates if relevant, prediction distributions, actual outcomes, precision/recall over time, ROC-AUC over time, KS/Gini over time, calibration over time, stability by segment, business impact, and exceptions or overrides.

Retraining triggers include performance below threshold, calibration weakening, data shifts, policy changes, economic changes, product mix changes, data pipeline changes, or new outcome data.

> **Encode**
> 
> Out-of-time validation tests whether a model works on future-like data. Drift happens when inputs, populations, or relationships change over time. Monitoring checks whether the model remains accurate, stable, calibrated, and appropriate for its intended use.

> **Reference**
> 
> - Out-of-time validation
> - Backtesting
> - Drift
> - Feature drift
> - Concept drift
> - Population drift
> - PSI
> - Data quality monitoring
> - Performance monitoring
> - Calibration monitoring
> - Retraining trigger
> - Model retirement

> **Retrieval Practice**
> 
> In banking, I would not rely only on a random train/test split. I would want out-of-time validation to see whether the model performs on a later period. After deployment, I would monitor input data, score distributions, model performance, calibration, and business outcomes to detect drift or degradation.

> **Interleaving Question**
> 
> What is the difference between model validation and model monitoring? Validation happens before or during approval to test whether the model is conceptually sound and performs well enough for use. Monitoring happens after deployment.

> **Overlearning Statement**
> 
> A model can be valid at launch and still become weak later. That is why monitoring matters.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Part 3: Days 21-30 — Model Risk, Governance, Interview Execution, and Final Readiness

## Day 21 — Model Risk Management

> **Goal**
> 
> Understand model risk management at a practical level.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand model risk management at a practical level.

> **Prime**
> 
> What could go wrong if a bank uses a bad model or uses a good model the wrong way?

### Learn

Model risk asks what could go wrong if a bank uses a bad model or uses a good model the wrong way. The bank could misprice risk, miss likely defaults, unfairly impact customers, take excessive credit losses, over-contact low-risk customers, violate internal policy, trust an opaque vendor model, or use a model outside its intended purpose.

Model risk can exist even if the math is technically correct. A default model may have good ROC-AUC, but if it was trained on outdated data, poorly calibrated, and used for a different product, it creates model risk.

Models can fail because of bad data, wrong target definition, leakage, poor feature engineering, overfitting, weak validation, poor calibration, unstable performance, bad documentation, misuse by the business, lack of monitoring, vendor opacity, or changing economic conditions.

In April 2026, the Federal Reserve issued SR 26-2, revised model risk management guidance that supersedes SR 11-7 and SR 21-8. The key interview point is that model risk management should be risk-based and tailored to size, complexity, model-risk profile, development/use, validation/monitoring, and governance/controls.

> **Encode**
> 
> Model risk is the risk that a model is wrong, misused, poorly documented, poorly monitored, or not appropriate for the business decision it supports. In banking, model risk management ensures models are developed, validated, governed, and monitored responsibly.

> **Reference**
> 
> - Model risk
> - Model inventory
> - Intended use
> - Conceptual soundness
> - Outcome analysis
> - Ongoing monitoring
> - Effective challenge
> - Model governance
> - Model owner
> - Model validator
> - Materiality
> - Limitations
> - Assumptions
> - Controls

> **Retrieval Practice**
> 
> Model risk management exists because models can affect financial, operational, regulatory, and customer outcomes. A strong model is not just accurate; it is appropriate for its intended use, validated, documented, monitored, and governed.

> **Interleaving Question**
> 
> Can a model with good ROC-AUC still be risky? Yes. ROC-AUC only tells me ranking ability; the model may still be poorly calibrated, stale, unstable, poorly documented, or used outside its intended purpose.

> **Overlearning Statement**
> 
> A model is not bank-ready just because it performs well. It must also be explainable, validated, documented, monitored, and governed.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 22 — Model Lifecycle and Model Development Control

> **Goal**
> 
> Understand how a model moves from idea to controlled business use.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand how a model moves from idea to controlled business use.

> **Prime**
> 
> What are the stages between a business question and a production-ready model?

### Learn

A bank model lifecycle usually includes business problem definition, intended use, target definition, data sourcing, data quality review, feature engineering, model development, model comparison, performance evaluation, validation, documentation, approval or governance review, deployment or operational use, monitoring, change management, and retraining or retirement.

Start with the business decision, not the algorithm. Bad framing is “I want to build a random forest.” Good framing is “The business needs to identify which accounts are most likely to default in the next 90 days so it can prioritize outreach.”

Intended use defines what the model supports: collections outreach, expected loss estimation, customer segmentation, manual review, portfolio monitoring, or vendor validation. A model built for one purpose may not be appropriate for another.

Target definition defines the outcome: default within 90 days, 60+ DPD within 6 months, charge-off within 12 months, payment within 30 days, self-retrieval after impound, or recovery amount after repossession.

Data and features must be available at prediction time. Avoid leakage. If predicting default in the next 90 days, features must come from before the prediction date.

Development and comparison usually start with logistic regression as an interpretable baseline, random forest as a stronger nonlinear baseline, and XGBoost if performance lift justifies complexity.

> **Encode**
> 
> A model lifecycle starts with the business decision and ends with monitoring. The model must have a clear intended use, target definition, model-ready data, validation evidence, documentation, governance approval, and monitoring plan.

> **Reference**
> 
> - Intended use
> - Target definition
> - Feature availability
> - Data lineage
> - Baseline model
> - Challenger model
> - Validation evidence
> - Approval workflow
> - Monitoring plan
> - Change control

> **Retrieval Practice**
> 
> I would start by defining the business objective, intended use, target variable, and prediction window. Then I would create a model-ready dataset, build a baseline model, compare stronger models, evaluate performance, validate on out-of-time data, document assumptions and limitations, and define monitoring before production use.

> **Interleaving Question**
> 
> Why should model development start with intended use instead of the algorithm? Intended use determines target variable, performance requirements, interpretability needs, governance burden, documentation depth, and monitoring plan.

> **Overlearning Statement**
> 
> Start with the decision, not the algorithm.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 23 — Model Documentation

> **Goal**
> 
> Learn what belongs in a model document and how to speak about it in an interview.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Learn what belongs in a model document and how to speak about it in an interview.

> **Prime**
> 
> If a risk partner reviewed my model six months later, what would they need to understand?

### Learn

A strong model document explains what the model is, why it exists, how it was built, how it performs, how it should be used, and what its limitations are.

Structure: executive summary, business objective, intended use, target definition, data sources, data preparation, feature list, methodology, performance results, model selection rationale, limitations, and monitoring plan.

Intended use should state what the model is and is not used for. Example: “The model is intended to support operational prioritization. It is not intended to make automated adverse credit decisions without additional policy and compliance review.”

Target definition should include observation window, performance window, exclusions, labeling rules, and treatment of missing or ambiguous outcomes.

Data preparation should document filtering logic, joins, missing value handling, outlier handling, duplicates, date logic, feature creation, and leakage prevention.

Performance results should include ROC-AUC, precision, recall, F1, KS, Gini, lift, calibration, confusion matrix, and out-of-time validation when relevant. Do not just report metrics; interpret them.

Limitations may include data constraints, missing values, population drift, limited observation period, policy changes, economic conditions, vendor data quality, feature proxy risk, calibration limitations, and out-of-scope uses.

> **Encode**
> 
> Model documentation is the evidence trail that explains the model’s purpose, data, target, methodology, performance, limitations, intended use, and monitoring plan. It allows risk partners and future users to understand whether the model is appropriate and controlled.

> **Reference**
> 
> - Model development document
> - Executive summary
> - Intended use
> - Target definition
> - Observation window
> - Performance window
> - Feature list
> - Model selection rationale
> - Limitations
> - Monitoring plan

> **Retrieval Practice**
> 
> A strong model document should let someone understand what the model does, why it exists, what data it uses, how the target was defined, how the model was validated, what its limitations are, and how it will be monitored after use.

> **Interleaving Question**
> 
> Why is documentation part of model risk management? Undocumented models are hard to validate, hard to monitor, hard to challenge, and easy to misuse.

> **Overlearning Statement**
> 
> Documentation is not paperwork. It is the control record for how the model should be understood, used, validated, and monitored.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 24 — Independent Validation and Effective Challenge

> **Goal**
> 
> Understand what validation means in a bank and how it differs from simply checking model accuracy.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand what validation means in a bank and how it differs from simply checking model accuracy.

> **Prime**
> 
> If I did not build the model, how would I challenge whether it is safe and appropriate to use?

### Learn

Independent validation is a review of the model by people who were not the original developers or who have enough independence to challenge the work. The goal is not to attack the model; it is to make sure it is sound, appropriate, and controlled.

Conceptual soundness asks whether the model makes sense: business problem, target variable, features, method, assumptions, leakage, exclusions, and complexity.

Outcome analysis asks whether the model performs well: training data, test data, out-of-time performance, calibration, segment stability, baseline comparison, and business value.

Ongoing monitoring asks whether the model continues to work: input stability, score distribution shifts, performance degradation, calibration weakening, business outcomes, overrides, and data-quality issues.

Effective challenge means validators, risk partners, or control partners have enough authority, expertise, and independence to question the model. A strong model developer is not defensive; they answer with evidence.

Your Wells Fargo independent testing background helps here: it trained you to look at evidence, thresholds, documentation, challenge, repeatability, and risk alignment.

> **Encode**
> 
> Independent validation tests whether the model is conceptually sound, performs as expected, and can be monitored over time. Effective challenge means risk partners can question assumptions, methods, data, thresholds, and limitations before the model is relied on.

> **Reference**
> 
> - Independent validation
> - Conceptual soundness
> - Outcome analysis
> - Ongoing monitoring
> - Effective challenge
> - Benchmark model
> - Backtesting
> - Sensitivity analysis
> - Challenger model
> - Validation findings

> **Retrieval Practice**
> 
> Validation is broader than checking accuracy. It includes conceptual soundness, data quality, target definition, methodology, performance, calibration, stability, limitations, and monitoring. In a bank, validation also requires effective challenge from risk or control partners.

> **Interleaving Question**
> 
> How is validation different from testing? Testing may check expected output or performance thresholds; validation challenges whether the model is appropriate for its intended use, conceptually sound, stable, explainable, and governed.

> **Overlearning Statement**
> 
> Validation asks not only “does it work?” but “is it appropriate, controlled, and safe to use?”

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 25 — Production Readiness, Deployment, and Monitoring

> **Goal**
> 
> Understand what it means for a model to be production-ready.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Understand what it means for a model to be production-ready.

> **Prime**
> 
> What has to be true before a model can safely support real business decisions?

### Learn

A model is production-ready when it can be used reliably, monitored, reproduced, and controlled.

Production readiness requires a stable data pipeline: documented sources, scheduled refresh, stable definitions, monitored missing values, reliable joins, source system documentation, and clear data lineage.

Reproducible model build means code is version controlled, packages are documented, training data version is known, model parameters are stored, model artifact is saved, and evaluation results can be reproduced.

Clear scoring process means scoring is batch or real time, scores are updated on schedule, stored in a known place, consumed by known users, and exceptions are logged.

Thresholds and business actions must be documented: what score triggers action, who owns the action, whether manual review exists, whether overrides are allowed, whether decisions are tracked, and how customer impact is considered.

Monitor technical behavior, model behavior, and business behavior: missing values, drift, score distribution, pipeline failures, ROC-AUC, precision, recall, KS, Gini, lift, calibration, intervention volume, cure rate, default rate, recovery rate, customer complaints, and override rates.

Your MLOps exposure helps because you think beyond model training into reproducibility, monitoring, deployment, and lifecycle management.

> **Encode**
> 
> A production-ready model has reliable data, reproducible code, controlled scoring, documented thresholds, monitoring, ownership, and change management. A model that only works in a notebook is not production-ready.

> **Reference**
> 
> - Batch scoring
> - Real-time scoring
> - Model artifact
> - Data lineage
> - Feature pipeline
> - Version control
> - Model registry
> - Monitoring dashboard
> - Change management
> - Rollback plan
> - Retraining trigger

> **Retrieval Practice**
> 
> To make a model production-ready, I would confirm the data pipeline is reliable, the model build is reproducible, scoring is controlled, thresholds are documented, outputs connect to business action, and monitoring is in place for data quality, model performance, calibration, drift, and business outcomes.

> **Interleaving Question**
> 
> How does MLOps support model risk management? MLOps supports reproducibility, version control, deployment discipline, monitoring, auditability, and change management. It does not replace governance, but it makes governance easier to execute.

> **Overlearning Statement**
> 
> A notebook model is not production-ready until it is reproducible, monitored, controlled, and connected to a business process.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 26 — Resume Story Mapping

> **Goal**
> 
> Turn your resume into interview stories.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Turn your resume into interview stories.

> **Prime**
> 
> Which story proves I can do this job?

### Learn

You need five stories ready: ABC Auto Finance clustering / decision-tree model, lien verification vendor validation, impound lifecycle analytics, SCRA impact analysis, and Wells Fargo independent testing and validation.

Use this structure: Situation, Task, Action, Result, and Model-risk angle. The model-risk angle is the part most candidates miss.

ABC Auto Finance story: the business needed better ways to segment customers and prioritize actions based on recovery percentage, RPC rate, and payment rate. You used Python, pandas, scikit-learn, clustering, and decision-tree modeling to identify customer groups and decision patterns, then translated outputs into recommendations. Model-risk angle: decision support, not automated decisioning; focus on interpretability, segment profiling, and business sense validation.

Lien verification story: the business needed to compare vendors against a source of truth. You built a validation framework against ADD123, used a 3×3 validation matrix, and applied McNemar’s test to assess paired classification outcomes. Model-risk angle: source-of-truth validation and whether output could be trusted for operational decisions.

Impound lifecycle story: the business had lien-loss exposure. You built a Python and Oracle SQL pipeline using CTE logic across 12-month windows, surfaced a $6.5M annual problem, and identified customer self-retrieval as a major driver. Model-risk angle: data lineage, event definitions, timing logic, and stakeholder trust.

SCRA story: protected customer populations required careful analysis. You applied inferential statistics while respecting compliance sensitivity. Model-risk angle: separate statistical findings from business assumptions and frame sensitive analysis carefully.

Wells Fargo ITV story: independent challenge over risk-taking activities. You reviewed controls, built dashboards, and supported enterprise risk evaluation. Model-risk angle: evidence, thresholds, documentation, challenge, and repeatability.

> **Encode**
> 
> My strongest interview stories should not only describe what I built. They should explain the business problem, data, method, validation, result, and risk/control angle.

> **Reference**
> 
> - Situation
> - Task
> - Action
> - Result
> - Model-risk angle
> - Source of truth
> - Assumptions
> - Limitations
> - Business impact

> **Retrieval Practice**
> 
> Pick one story and say it in 2 minutes, then 60 seconds, then 30 seconds. That is how you build fluency.

> **Interleaving Question**
> 
> Which story should I use for model validation? Lien verification vendor validation. Which story for business impact? Impound lifecycle analytics. Which story for machine learning? ABC Auto Finance clustering / decision-tree model.

> **Overlearning Statement**
> 
> Every story needs five parts: problem, data, method, validation, result.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 27 — Technical Mock Interview

> **Goal**
> 
> Practice high-probability technical questions.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Practice high-probability technical questions.

> **Prime**
> 
> Can I explain this clearly without notes?

### Learn

Walk me through a model you built. Strong structure: business problem, target/outcome, data source, preparation, models tested, evaluation, validation, business result, limitation, and improvement plan.

Example model answer: “One project involved segmenting an 80K+ customer auto finance portfolio using recovery percentage, RPC rate, and payment-rate behavior. The business needed better targeting logic. I used Python, pandas, and scikit-learn to test clustering and decision-tree approaches. Clustering revealed natural groups; tree logic made the segmentation explainable. I treated the output as decision support, validated whether segments made business sense, and translated results into campaign targeting recommendations.”

Choose between logistic regression, random forest, and XGBoost by business use case. Logistic regression when interpretability and governance matter; random forest for stronger nonlinear performance; XGBoost when performance lift justifies tuning, explainability, and monitoring burden.

Data leakage happens when the model uses information unavailable at prediction time. It can make a model look strong in testing but fail in production.

Calibration checks whether predicted probabilities match actual outcomes. Class imbalance means accuracy can mislead, so focus on precision, recall, PR-AUC, lift, and top-risk deciles.

ROC-AUC measures ranking across thresholds. Precision and recall measure performance after a threshold is chosen.

Validate target definition, data quality, feature logic, leakage controls, model performance, calibration, stability, out-of-time results, segment-level behavior, assumptions, limitations, and monitoring requirements.

Model drift means the data or relationships changed. Expected loss equals PD × LGD × EAD. Model risk is the risk that a model is wrong, misused, poorly monitored, poorly documented, or not appropriate for intended use.

> **Encode**
> 
> Technical interview answers should be structured around business problem, target, data, model, validation, result, limitation, and monitoring.

> **Reference**
> 
> - Modeling
> - Metrics
> - Credit risk
> - Validation
> - Governance
> - Production
> - Communication

> **Retrieval Practice**
> 
> Record yourself answering five questions. Listen back. Be strict. Cut rambling.

> **Interleaving Question**
> 
> Can I connect this technical answer to one of my resume stories? For every answer, connect back to your experience.

> **Overlearning Statement**
> 
> Business problem → target → data → model → validation → result → limitation.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 28 — Behavioral Interview and Executive Communication

> **Goal**
> 
> Prepare for the non-technical part of the interview.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Prepare for the non-technical part of the interview.

> **Prime**
> 
> Can I explain my career move clearly and credibly?

### Learn

Tell me about yourself: “I’m a data scientist and analytics professional with a background in financial services, risk analytics, and regulated environments. Most recently, I’ve worked in auto finance strategy and analytics, where I’ve built Python and SQL pipelines, developed segmentation and decision-tree models, validated vendor outputs against source-of-truth data, and translated analysis into executive recommendations. Earlier, I worked in independent testing and validation at Wells Fargo and risk management implementation at S&P Global, so I’m comfortable thinking about analytics through a governance and control lens.”

Why USAA: “USAA stands out because the mission connects personally with my military background, but the role itself also fits professionally. It sits at the intersection of banking, model development, risk, and responsible AI/ML. I’m interested in doing technical work that supports real financial decisions, but in a controlled, explainable, member-aligned way.”

Why data science instead of MLOps: “I’m still interested in MLOps long term, but I realized that to be strong in AI/ML systems, I need deeper hands-on model-development depth. This role lets me strengthen the modeling, validation, credit-risk, and business-decision side. My MLOps exposure is still useful because I think about reproducibility, monitoring, deployment, and model lifecycle.”

Leadership influence story: use impound lifecycle analytics. The suspected issue needed sizing and drivers; you built a Python/Oracle SQL pipeline, surfaced $6.5M annual lien-loss exposure, identified customer self-retrieval as a driver, and translated findings into executive recommendations.

Work challenged story: use vendor validation. Different sources did not always align, so you built a validation matrix and used source-of-truth logic. You welcomed challenge because it improved the recommendation.

Explaining technical work simply: use clustering/decision tree. Instead of presenting the model as an algorithm, explain it as grouping accounts by behavior and prioritizing action.

> **Encode**
> 
> My behavioral answers should show that I can communicate, influence, handle ambiguity, work with risk partners, and turn technical work into business action.

> **Reference**
> 
> - Leadership influence
> - Technical challenge
> - Data quality issue
> - Compliance/risk partnership
> - Mentoring
> - Ambiguous problem
> - Executive presentation
> - Model limitation

> **Retrieval Practice**
> 
> Practice these five answers out loud: tell me about yourself, why USAA, why data science instead of MLOps, tell me about a model you built, and tell me about a time your analysis changed a decision.

> **Interleaving Question**
> 
> How do I explain the same project to a data scientist, risk partner, and executive? Data scientist: method. Risk partner: validation and controls. Executive: business action and impact.

> **Overlearning Statement**
> 
> My story is banking analytics plus model development plus risk governance, with MLOps as an added lifecycle strength.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 29 — Weakness Repair and Interleaving

> **Goal**
> 
> Find and repair weak spots before final rehearsal.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Find and repair weak spots before final rehearsal.

> **Prime**
> 
> Where would I get exposed in an interview?

### Learn

Likely weak spots include calibration, KS/Gini/lift, XGBoost tuning, model documentation, model risk language, credit-risk vocabulary, class imbalance, data leakage, out-of-time validation, and explaining your own projects without rambling.

Use a weakness-repair loop: pick three weak topics, re-prime each topic, re-encode it in plain English, retrieve it without notes, interleave it with another concept, and overlearn one automatic sentence.

High-value drill: If XGBoost has the best ROC-AUC, should we automatically choose it? No. Compare performance lift against complexity, explainability, calibration, stability, monitoring, and governance burden.

High-value drill: If the model has 95% accuracy, is it good? Not necessarily. If the default rate is only 5%, a model that predicts no default for everyone could be 95% accurate but useless.

High-value drill: If a model has strong ROC-AUC but poor calibration, it may rank customers well but produce inaccurate probability estimates. That matters if probabilities are used for expected loss, thresholds, or risk bands.

High-value drill: Validation checks whether the model is appropriate before or during approval. Monitoring checks whether it continues to work after deployment.

High-value drill: Target definition matters because predicting 30-day delinquency, 90-day default, charge-off, recovery, and cure are different problems with different features, validation windows, and business uses.

> **Encode**
> 
> Weakness repair means identifying the concepts I cannot explain clearly, re-encoding them in plain English, and practicing them through comparison questions.

> **Reference**
> 
> - Calibration vs. discrimination
> - Validation vs. monitoring
> - Random forest vs. XGBoost
> - Precision vs. recall
> - PD vs. expected loss
> - Segmentation vs. prediction
> - Model performance vs. model governance

> **Retrieval Practice**
> 
> Do a 20-minute oral exam with no notes. Answer 10 questions. Mark every answer as green, yellow, or red. Only repair yellow and red.

> **Interleaving Question**
> 
> Can I answer curveball questions by combining concepts? Example: a high-performing model may be rejected by validation because of weak documentation, unstable out-of-time performance, poor calibration, leakage concerns, insufficient explainability, or unclear intended use.

> **Overlearning Statement**
> 
> Interview readiness means I can explain concepts when they are mixed together, not just when they appear one at a time.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Day 30 — Final Interview Rehearsal

> **Goal**
> 
> Put everything together.

> **Why This Matters for the USAA Senior Data Scientist Role**
> 
> Put everything together.

> **Prime**
> 
> What do I want the interviewer to remember about me?

### Learn

90-second intro: “I’m a data scientist and analytics professional with a background across financial services, risk analytics, and regulated environments. In my current auto finance strategy and analytics role, I work with Python, SQL, and scikit-learn to build analytics pipelines, customer segmentation models, decision-support tools, and validation frameworks. One example is my work segmenting an 80K+ customer portfolio using recovery, RPC, and payment behavior, and another is a vendor validation framework where I compared lien verification outputs against source-of-truth data using statistical testing and a structured validation matrix.”

3-minute model walkthrough: use ABC Auto Finance segmentation. Explain business problem, behavioral outcomes, Python/pandas/scikit-learn, clustering and decision-tree approaches, non-technical interpretability, business-sense validation, campaign targeting, limitation, and how you would extend it into supervised default or cure modeling with ROC-AUC, precision, recall, lift, calibration, out-of-time stability, and monitoring.

Model validation story: use lien verification. Explain vendor outputs, ADD123 source-of-truth results, 3×3 validation matrix, McNemar’s test, error types, assumptions, and evidence-based leadership recommendation.

Why this role: “This role fits because it combines applied model development, credit-risk analytics, validation, and model governance. My background is analytics in regulated environments where outputs need to be explainable and useful for business decisions. My MLOps awareness adds reproducibility, monitoring, and lifecycle thinking.”

Why USAA: mission connects with military background and the role sits at the intersection of bank AI/ML, credit-risk model development, model governance, and analytics that influence real decisions.

Questions to ask: How does the team balance predictive performance with explainability and model governance? What types of models are most common? How does the team collaborate across developers, validators, engineering, and business stakeholders? What does a successful first 90 days look like? Are models used for direct decisioning, decision support, portfolio monitoring, or a mix?

Final mock interview: Round 1 intro, Round 2 technical, Round 3 behavioral, Round 4 closing statement.

> **Encode**
> 
> Final readiness means I can explain who I am, what I have built, how I validate models, how I think about model risk, and why this role fits my next step.

> **Reference**
> 
> - 90-second intro
> - 3-minute model walkthrough
> - 5 STAR stories
> - 10 technical answers
> - 5 questions for interviewer
> - Weakness list
> - Closing statement

> **Retrieval Practice**
> 
> Do the full mock interview out loud. Then repeat only the weakest answers.

> **Interleaving Question**
> 
> Can I connect every answer back to business value, model quality, or governance? If not, tighten the answer.

> **Overlearning Statement**
> 
> I am not just a tool user. I understand the full path from business problem to model, validation, governance, monitoring, and business decision.

### Completion Checklist

☐ I understand the concept.

☐ I can explain it in plain English.

☐ I can connect it to a banking use case.

☐ I can answer at least one interview question about it.

☐ I completed retrieval practice without notes.

## Final 30-Day Course Output

Model Lifecycle Summary

Classification Metrics Cheat Sheet

Model Comparison Sheet

Advanced Model Comparison Sheet

Credit Risk Cheat Sheet

Model Validation Cheat Sheet

Model Risk Management Brief

Model Documentation Template

Resume Story Map

Final Interview Packet

That is the real course completion standard. Not “I watched a course.” Not “I read notes.” The standard is: “I can explain and defend these concepts in an interview using my own experience.”

## The Final Mental Model

A bank data scientist starts with a business problem.

They define the target.

They build model-ready data.

They prevent leakage.

They start with a baseline.

They compare stronger models.

They evaluate performance.

They check calibration and stability.

They validate against future-like data.

They document assumptions and limitations.

They connect scores to business action.

They monitor after deployment.

They work with risk, compliance, data engineering, and business partners.

They do not chase the fanciest model.

They choose the model that is accurate enough, explainable enough, stable enough, and governable enough for the decision it supports.

## QA Checklist

☑ All 30 daily lessons included: 30 of 30.

☑ Every day includes Goal, Why This Matters, Prime, Learn, Encode, Reference, Retrieval Practice, Interleaving Question, Overlearning Statement, and Completion Checklist.

☑ The course preserves the finalized learning-system structure: priming, encoding, reference, retrieval, interleaving, and overlearning.

☑ The document includes a dynamic Table of Contents field and a static day navigation table.

☑ The document is formatted for print readability with page breaks, shaded study blocks, and consistent headings.
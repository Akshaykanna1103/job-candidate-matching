# Decision Log — Job Candidate Matching and Ranking System

## 1. Objective

The project investigates approaches for matching candidate resumes with job descriptions. Decisions were made to compare lexical retrieval, semantic representations, explicit skill matching and supervised classification.

## 2. Data Preparation

**Decision:** Separate preprocessing, dataset construction and model evaluation into distinct components.

**Rationale:** This makes the pipeline easier to inspect, reproduce and evaluate.

**Implementation:** C1 handles dataset preparation, text preprocessing and data splitting.

**Trade-off:** Preprocessing choices can affect the vocabulary, semantic representations and downstream matching scores.

## 3. Text Representation

**Decision:** Evaluate TF-IDF and Word2Vec as alternative text representations.

**Rationale:** TF-IDF captures lexical importance, while Word2Vec represents words using learned vector representations.

**Implementation:** C2 implements the two representation approaches.

**Trade-off:** TF-IDF can be sensitive to vocabulary overlap. Word2Vec can capture semantic relationships but depends on the training corpus and vocabulary coverage.

## 4. Skill Extraction and Matching

**Decision:** Add a canonical skill lexicon, alias normalisation and fuzzy skill matching.

**Rationale:** Semantic similarity alone may not sufficiently distinguish candidates with specific technical skills.

**Implementation:** C3 extracts and normalises skills and calculates skill matching scores. Section-aware matching also retains evidence from resume sections.

**Trade-off:** A manually maintained lexicon can miss emerging technologies or introduce false matches through ambiguous aliases.

## 5. Ranking Fusion

**Decision:** Combine semantic similarity and skill matching using a weighted ranking score.

\[
S_{\text{final}}=0.70S_{\text{semantic}}+0.30S_{\text{skill}}
\]

**Rationale:** The semantic component captures broader textual relevance, while the skill component contributes explicit technical skill evidence.

**Implementation:** C4 implements ranking fusion and evaluates alternative configurations.

**Trade-off:** The weights influence ranking order and may not generalise to every job category.

**Evaluation decision:** The current 70:30 configuration was retained as the working configuration. The exploratory human-review evaluation found the highest average Spearman correlation for Word2Vec + Skills (0.7580). This does not establish that 70:30 is globally optimal.

## 6. Classification Models

**Decision:** Evaluate SVM and feed-forward neural network classifiers.

**Rationale:** These provide alternative supervised approaches for predicting candidate-job pair relevance.

**Implementation:** C5 implements SVM classification, while C6 implements the neural network, including feature scaling and model evaluation.

**Trade-off:** The models depend on the quality and representativeness of training labels.

## 7. Data Splitting

**Decision:** Split data at candidate level.

**Rationale:** Candidate-level separation helps prevent the same candidate from appearing in training and evaluation sets.

**Implementation:** Candidate groups are separated into training, validation and test partitions before pair-level model evaluation.

**Limitation:** The job descriptions are shared across partitions. The evaluation therefore concerns unseen candidates for known job descriptions, not unseen job descriptions.

## 8. Proxy Labels

**Decision:** Use job-family equality as a proxy relevance label for supervised classification.

**Rationale:** It provides a reproducible way to construct training targets when independently annotated relevance labels are unavailable.

**Implementation:** A candidate-job pair receives a positive label when the candidate and job description share the same job-family category.

**Limitation:** Job-family equality is not equivalent to actual candidate suitability. High classification scores against these labels should not be interpreted as verified recruitment performance.

## 9. Feedback Analysis

**Decision:** Implement a separate feedback sentiment-analysis component.

**Rationale:** Feedback can provide an additional source of information about system performance and user experience.

**Implementation:** C7 contains feedback preprocessing, sentiment feature construction, training and evaluation scripts.

## 10. Integrated Pipeline

**Decision:** Develop C8 to combine candidate preprocessing, semantic similarity and skill matching into an integrated ranking workflow.

**Rationale:** A single pipeline makes it possible to generate ranked candidate outputs for a supplied job description.

**Implementation:** C8 uses the processed resume sections, C2 representations and C3 skill-matching functionality, and produces ranking results.

## 11. Evaluation Decisions

**Decision:** Use multiple ranking metrics instead of relying on one metric.

**Rationale:** Spearman correlation measures ranking agreement, NDCG evaluates the ordering of relevant candidates near the top, and Precision@K measures the proportion of relevant candidates in the top K.

**Limitation:** The exploratory manual evaluation contains 54 candidate-job pairs, with nine pairs per job description. Judgments were based on processed information rather than independent verification of original resumes. Results are therefore preliminary.

## 12. Future Improvements

- Obtain independently annotated candidate-job relevance judgments.
- Expand evaluation to a larger and more representative sample.
- Investigate skill extraction coverage and false-positive matches.
- Evaluate ranking weights on a separate validation set.
- Evaluate fairness across relevant candidate groups where appropriate data and permissions are available.
- Test generalisation to previously unseen job descriptions.
- Improve feedback collection and use it to guide future system improvements.

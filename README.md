# EventAlign: Uncertainty-Aware Event Matching with Temporal and Graph-Based Evidence

**EventAlign** is an experimental research project exploring how semantic representations, event triggers, entity information, temporal context, uncertainty indicators, and graph-derived evidence can improve event matching.

Inspired by the research direction of **LLM4NA**, this project investigates whether combining multiple types of contextual evidence can help distinguish mentions referring to the same underlying event from mentions describing different events.

The implementation uses the **MAVEN-ERE** dataset and focuses on within-document event-pair classification.

## Research Motivation

Two event mentions may describe the same real-world event using different expressions. Conversely, two different events may use nearly identical words or event triggers.

For example:
- "The aircraft crashed."
- "The plane crash occurred."

These mentions may refer to the same event despite their different wording.

However, two sentences containing the word "arrested" may describe entirely different arrests.

This makes event matching more challenging than ordinary sentence similarity.

EventAlign explores the use of multiple evidence sources to address this problem.

## Project Objectives

- Develop semantic representations of event mentions.
- Incorporate event trigger information into sentence representations.
- Use named entities to capture shared participants and locations.
- Incorporate temporal information from event-time annotations.
- Represent missing and incomplete evidence through uncertainty indicators.
- Construct lightweight pair-level event evidence graphs.
- Investigate the reliability of LLM-generated supervision.
- Evaluate how different feature groups affect event matching performance.

## Dataset

This project uses **MAVEN-ERE**, a dataset containing event mentions and event-relation annotations.

Dataset: [MAVEN-ERE on Hugging Face](https://huggingface.co/datasets/MaYiding/MAVEN-ERE)

Research paper: [MAVEN-ERE: A Unified Large-scale Dataset for Event Coreference, Temporal, Causal, and Subevent Relation Extraction](https://aclanthology.org/2022.emnlp-main.60/)

The dataset provides event coreference annotations that allow us to construct positive and negative event pairs:

- **Positive pairs:** Both event mentions belong to the same event cluster.
- **Hard negative pairs:** Event mentions belong to different clusters but share the same event type.
- **Random negative pairs:** Event mentions belong to different clusters and have different event types.

An important distinction is that MAVEN-ERE provides within-document event coreference supervision. Therefore, the current experiments evaluate within-document event matching rather than cross-publisher or cross-document alignment.

## Methodology

The implementation was developed incrementally, with each experiment addressing limitations observed in the previous approach.

### 1. Sentence-Level Semantic Baseline

Used `sentence-transformers/all-MiniLM-L6-v2` to generate sentence embeddings and calculate semantic similarity between event mentions.

The initial model struggled to distinguish different event instances, particularly when they appeared in semantically similar contexts.

### 2. Trigger-Aware Representations

Event triggers were identified using their annotated offsets and incorporated into sentence representations.

Trigger marking alone did not improve performance, suggesting that trigger information needed to be combined with other evidence.

### 3. Feature Fusion

Combined the following features:

- Sentence similarity
- Trigger similarity
- Exact trigger matching
- Lexical trigger similarity
- Event type agreement

An ablation study showed that combining multiple features performed better than relying on sentence similarity alone.

Further analysis revealed that event type agreement was particularly useful for separating random negatives but could not distinguish hard negatives. It was therefore removed from the hard-negative evaluation.

### 4. Entity Information

Used spaCy's `en_core_web_sm` model to extract named entities and calculate:

- Entity Jaccard similarity
- Shared entity count
- Shared person evidence
- Shared location evidence
- Shared organization evidence

Entity features provided only a marginal improvement, indicating that shared entities alone cannot reliably establish event identity.

### 5. Temporal Context

Inspected the dataset's TIMEX annotations and temporal relations.

To avoid potential target leakage, the model used event-to-time associations rather than direct event-to-event temporal relations as predictive features.

Extracted features included:

- Whether both events have temporal information
- Whether their time-presence patterns match
- Similarity between time expressions
- Temporal type agreement

Temporal information produced a substantial improvement in validation performance.

### 6. Uncertainty Representation

Added indicators to represent missing or incomplete evidence:

- Missing shared-entity evidence
- Missing temporal information
- Partial temporal information
- Low sentence-context similarity
- Low trigger similarity

These are operational evidence indicators, not calibrated uncertainty probabilities.

### 7. Lightweight Event Graph Construction

Constructed pair-level evidence graphs representing:

- The two event mentions
- Associated temporal evidence
- Shared entity evidence

Graph-derived features included:

- Number of temporal nodes
- Number of temporal edges
- Number of shared times
- Shared entity evidence
- Total graph edges

These features were incorporated into the final classifier.

**Note:** This implementation uses lightweight graph-derived features. It does not implement a full hypergraph neural network.

### 8. LLM Teacher Experiment

Investigated whether an LLM could provide additional supervision for ambiguous event pairs.

Used Groq with the `openai/gpt-oss-120b` model.

Twenty ambiguous training examples were selected. The teacher received event triggers and sentence contexts and returned:

- SAME or DIFFERENT prediction
- Confidence score
- Short explanation

Results:

| Metric | Result |
|---|---:|
| Evaluated pairs | 20 |
| Correct predictions | 10 |
| Incorrect predictions | 10 |
| Overall agreement | 50.00% |
| Predictions with confidence ≥ 80 | 17 |
| Accuracy among high-confidence predictions | 58.82% |

The teacher's confidence scores were not sufficiently reliable. Consequently, its predictions were excluded from final student-model training.

This experiment highlights a limitation of using LLM-generated labels for event matching when contextual evidence is ambiguous.

## Experimental Results

The following table summarizes the validation F1-scores across the main experiments.

| Experiment | Features | Validation F1 |
|---|---:|---:|
| Hard-negative baseline | 4 | 75.10% |
| Entity-aware model | 9 | 75.13% |
| Entity + temporal model | 13 | 81.82% |
| Uncertainty-aware model | 18 | 82.69% |
| **Final graph-enhanced model** | **23** | **85.90%** |

### Final Model Performance

The final model combines sentence, trigger, entity, temporal, uncertainty, and graph-derived features using Logistic Regression.

| Metric | Score |
|---|---:|
| Accuracy | 81.90% |
| Precision | 78.68% |
| Recall | 94.59% |
| F1-score | **85.90%** |
| Classification threshold | 0.38 |

### Confusion Matrix

Rows represent actual labels and columns represent predicted labels.

| | Predicted Different | Predicted Same |
|---|---:|---:|
| Actual Different | 1,085 | 606 |
| Actual Same | 128 | 2,236 |

The final model achieves strong recall for same-event pairs. However, distinguishing different events remains challenging, particularly when they share similar triggers and contextual information.

## Implementation Details

| Component | Implementation |
|---|---|
| Dataset | MAVEN-ERE |
| Environment | Google Colab |
| Sentence embeddings | all-MiniLM-L6-v2 |
| Named entity recognition | spaCy |
| Classifier | Logistic Regression |
| Feature scaling | StandardScaler |
| LLM teacher | Groq API |
| Teacher model | openai/gpt-oss-120b |
| Evaluation | Accuracy, Precision, Recall, F1-score |
| Graph representation | Lightweight pair-level evidence graphs |

## Running the Project

The experiments were developed in Google Colab.

1. Open the project notebook in Google Colab.
2. Install the required dependencies.
3. Load MAVEN-ERE from Hugging Face.
4. Execute the notebook cells in order.
5. Configure the Groq API key in Colab Secrets if you want to reproduce the optional LLM teacher experiment.

Example dataset loading:

```python
from datasets import load_dataset

dataset = load_dataset("MaYiding/MAVEN-ERE")
```

Example sentence embedding setup:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
```

For the optional LLM experiment, add a Colab Secret named `GROQ_API_KEY`. Do not place API keys directly in the notebook or commit them to GitHub.

The final student model does not require the LLM teacher API.

## Limitations

This project is an adapted experimental implementation inspired by LLM4NA, not a complete reproduction of the original architecture.

Current limitations include:

1. Experiments are limited to within-document event matching.
2. The current graph component uses engineered graph-derived features rather than a learned hypergraph neural network.
3. LLM-generated supervision was not included in final training because of low agreement with the dataset labels.
4. Self-reported LLM confidence was not a reliable measure of prediction correctness.
5. The final model still produces false positives when different events share similar contextual evidence.
6. The reported results are validation results and should not be interpreted as cross-source generalization performance.

## Future Work

Potential directions for further research include:

- Exploring stronger contextual event representations.
- Improving the distinction between similar but independent event instances.
- Investigating more reliable LLM-based supervision strategies.
- Exploring learned graph or hypergraph representations.
- Evaluating on datasets designed for cross-document or cross-source event alignment.
- Investigating generalization across different news sources.

## References

1. [MAVEN-ERE: A Unified Large-scale Dataset for Event Coreference, Temporal, Causal, and Subevent Relation Extraction](https://aclanthology.org/2022.emnlp-main.60/)
2. [MAVEN-ERE Dataset Repository](https://github.com/THU-KEG/MAVEN-ERE)
3. [Sentence Transformers](https://www.sbert.net/)
4. [spaCy](https://spacy.io/)
5. [Groq API Documentation](https://console.groq.com/docs/overview)

---

**Project Status:** Experimental implementation completed. The current version establishes a feature-based baseline for within-document event matching and provides an initial investigation of temporal, uncertainty-aware, graph-derived, and LLM-generated evidence.

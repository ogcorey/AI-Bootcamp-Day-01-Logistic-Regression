# Learning Journal — Day 2: Logistic Regression

**Date:** Day 2 of the AI Bootcamp series

---

## What I Learned

Today I moved from Linear Regression into Logistic Regression, and the shift in
thinking was bigger than I expected. It's not just "a new algorithm" — it's a
different category of problem entirely. Yesterday I was predicting numbers.
Today I'm predicting categories, and that changes almost everything downstream:
how you prep the data, what "correct" even means, and how you measure success.

The sigmoid function was the piece that finally made this click for me. Once I
understood that it's just squashing any number into a 0–1 range so it can be read
as a probability, the rest of the model made a lot more sense. It's a small piece
of math doing a lot of conceptual work.

## Biggest Insight

The biggest insight for me was realizing that accuracy alone can lie to you. I
built the model, saw 98% accuracy, and felt great — but then I actually looked at
the confusion matrix and the class balance in the dataset (357 benign vs. 212
malignant), and I realized I need to always check precision and recall separately,
especially recall on the "dangerous" class. In a medical context, missing a
malignant tumor is a much bigger deal than a false alarm. That's not something
accuracy tells you on its own.

## Challenges

Honestly, the trickiest part wasn't the model itself — scikit-learn makes training
almost too easy. The harder part was making myself slow down on the evaluation
side and actually interpret what each metric was telling me instead of just
printing numbers and moving on. I also had to be deliberate about fitting the
scaler only on the training data — it's a small detail but it's exactly the kind
of thing that quietly ruins a model's validity if you get it wrong.

## How This Connects to AI Evaluation

This is where today really tied back to the work I actually do. A lot of the
evaluation and annotation tasks I handle on Toloka — image quality checks,
transcription grading — are fundamentally classification judgments: does this
output meet the standard, yes or no? Reading about precision/recall trade-offs
today made me think differently about my own annotation decisions, especially
around how false positives and false negatives get weighted differently
depending on the task. Confidence scores (`predict_proba`) also mirror how a lot
of automated content moderation and LLM evaluation pipelines flag borderline
cases for human review instead of trusting a hard yes/no cutoff.

## Reflection

I'm noticing a pattern already after just two days: the "hard part" of ML isn't
writing the code, it's asking good questions about the data and the metrics. I
want to keep pushing myself to interpret results critically instead of just
accepting a good-looking number at face value.

## Tomorrow's Goal

Tomorrow I'm moving into Classification Metrics in more depth — I want to really
nail precision/recall trade-offs, threshold tuning, and when to use F1 vs. ROC-AUC
vs. something else entirely. I also want to start drafting how I'll frame this
week's projects on LinkedIn in a way that sounds like an evaluator, not just
someone following a tutorial.

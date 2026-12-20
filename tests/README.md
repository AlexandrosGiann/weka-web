# Weka Web tests

```
node tests/run-tests.cjs                       # fast tests, about 2 s
node tests/run-tests.cjs --data customer_support.arff           # + the customer-support data set (ZeroR, NaiveBayesMultinomial, IBk)
node tests/run-tests.cjs --full --data customer_support.arff    # + J48 and RandomForest (about 2.5 minutes)
```

The tests load the same JavaScript files as the browser (no build step, no dependencies; Node 18 or newer).
The customer-support data set (Bitext, used in "AI for Business – Project 1") is not part of the repository;
the tests that need it are skipped unless you pass its path with `--data` or the `CUSTOMER_SUPPORT` variable.

## What is tested

| Area | How |
|---|---|
| CSV / ARFF parsing | quotes, commas, `\'` escapes, Unicode, `{{placeholders}}`, missing values; text columns become `string` |
| Tokenisation | WordTokenizer, NGramTokenizer, lower-casing — compared with WEKA |
| Lovins stemmer, Rainbow stop words | compared with WEKA |
| StringToWordVector | 15 option sets (binary, counts, TF, IDF, TF-IDF, normalisation, words to keep per class, `-O`, minimum term frequency, stop words, stemmer, n-grams): attribute names and order, class index and every value of the fitted batch and of a second batch — compared with WEKA |
| Leakage | the vocabulary is fitted on training data only: FilteredClassifier, every cross-validation fold of all five models, hold-out splits, external test sets |
| Unknown words | ignored (zero vector) |
| Five models | ZeroR, NaiveBayesMultinomial, J48, RandomForest, IBk (K = 5) train, predict and explain |
| Metrics | confusion matrix totals, weighted F1 by hand, most confused pair and direction |
| Reproducibility | same seed → same folds and results; all models share the folds |
| Exports | CSV, JSON, Colab notebook (required scikit-learn pipeline; no claim that DecisionTreeClassifier equals J48) |
| Existing features | J48 / NaiveBayes / IBk / ZeroR on iris and weather give the WEKA 3.8.7 results; ordinary classifiers still refuse string attributes |
| customer_support (optional) | statistics; 10-fold CV accuracy, weighted F1 and the full confusion matrix of each model compared with WEKA |

## Reference files

* `fixtures/tiny-text.arff` — a small hand-written text data set (not taken from any external source).
* `fixtures/weka-stwv.json` — output of WEKA 3.8.7 (`weka.jar`, Java 8) for `tiny-text.arff`: StringToWordVector with 15 option sets, the Lovins stemmer, the Rainbow list and the tokenizers.
* `fixtures/weka-customer-support.json` — WEKA 3.8.7 10-fold cross-validation (`java.util.Random(1)`) of `FilteredClassifier` + `StringToWordVector -L` with the five models on `customer_support.arff`: accuracy, weighted precision / recall / F-measure, kappa and confusion matrix.

They were produced with Nashorn scripts run by `jjs -J-Dfile.encoding=UTF-8 -cp weka.jar …` (the scripts only call the public WEKA API: `StringToWordVector.setOptions`, `Filter.useFilter`, `Evaluation.crossValidateModel`).

## Results against WEKA 3.8.7 (customer_support.arff, 10-fold CV, seed 1, StringToWordVector -L)

| Model | WEKA accuracy | Weka Web accuracy | WEKA weighted F1 | Weka Web weighted F1 | Confusion matrix |
|---|---|---|---|---|---|
| ZeroR | 9.0909 % | 9.0909 % | NaN | 0.0152 ¹ | identical |
| NaiveBayesMultinomial | 98.0000 % | 98.0000 % | 0.9799 | 0.9799 | identical |
| J48 | 95.9091 % | 95.9091 % | 0.9595 | 0.9595 | identical |
| IBk (K = 5) | 92.0909 % | 92.0909 % | 0.9210 | 0.9210 | identical |
| RandomForest | 98.0909 % | 97.95 % (Node 24) · 97.91 % (Chrome 156) ² | 0.9808 | 0.9794 · 0.9789 ² | close, not identical |

¹ WEKA leaves the weighted F-measure undefined when a class is never predicted; Weka Web leaves those classes out of the average (counting them as 0 gives the same value, 0.0152, like scikit-learn's `zero_division=0`).
² Weka Web's RandomForest is its own implementation (bagging and random trees with WEKA's defaults) and does not reproduce WEKA's random number stream, so its numbers differ slightly. The test only requires agreement within 0.5 percentage points. Its result can also differ slightly between JavaScript engines: Chrome 156 and Node 24 return different last bits for some `Math.log` / `Math.exp` values, which changes a few ties between equally good splits. The other four models give the same numbers in both.

With `customer_support.csv` the class values are in order of appearance (PAYMENT, ORDER, …) instead of the ARFF order, so WEKA's stratified folds — and the numbers — are slightly different (e.g. IBk 92.36 %). Use the ARFF file to compare with WEKA.

## scikit-learn (the exported Colab notebook, run locally with scikit-learn 1.x)

The notebook uses TF-IDF, scikit-learn's own tokenizer and its own folds, so its numbers are comparable, not equal: e.g. 10-fold CV accuracy MultinomialNB 0.986, DecisionTreeClassifier 0.945, RandomForestClassifier 0.986, KNeighborsClassifier(5) 0.976, DummyClassifier 0.091.
DecisionTreeClassifier is CART (Gini, binary splits, no pessimistic pruning) and is **not** the same algorithm as J48 (C4.5).

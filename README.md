# ScamCheck

Scam and spam texts cost people money. ScamCheck scores a message, shows which words raised
the score and warns about common tactics. Messages never leave the browser.

## Model
- Data: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0), 5,171 messages after removing duplicates
- TF-IDF of words and word pairs; logistic regression compared with Naive Bayes using 5-fold cross-validation
- Cross-validation F1: logistic regression 0.968, Naive Bayes 0.960
- Held-out test set (1,035): precision 0.969, recall 0.947, F1 0.958
- Exported to JSON and re-implemented in JavaScript, with a test that compares both outputs

## Run
```bash
pip install -r requirements.txt && python train.py
python -m http.server   # http://localhost:8000
node --test
```

## Limitations
The data is mostly British and Singaporean English from around 2011. It can miss modern scams
(for example mobile money fraud) and other languages. The score is not a calibrated guarantee.
The extra warning rules are hand-written and not part of the measured results.

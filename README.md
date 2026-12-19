# Blog Emotion Classification System

An English text classification demo that runs on your device. Compare a short passage with five groups of examples and inspect the words behind the match. The Python command and the browser use the same model weights.

## Try the browser demo

**[Open Blog Emotion Lab](https://vamshi0011.github.io/Blog-Emotion-Classification-System/web/)** and select **Good news** or **Complaint** to compare their scores.

[Download the ZIP](https://github.com/vamshi0011/Blog-Emotion-Classification-System/archive/refs/heads/main.zip), extract it and open **web/index.html** in a modern browser. Keep the files in the web folder together. No account, server or API key is needed.

Try these passages, then change a few words and compare the scores.

| Passage | Expected match |
| --- | --- |
| I am happy and thrilled. | Joy |
| I feel lonely and sad. | Sadness |
| This made me furious. | Anger |
| I am worried and nervous. | Fear |
| I was surprised and stunned. | Surprise |
| The train arrives at noon. | Uncertain |

## Use Python

From the extracted folder, run with Python 3.10 or newer. No additional packages are required.

```sh
python emotion.py "I am nervous about my interview"
python emotion.py < passage.txt
python -m unittest discover -s tests -v
```

The command prints a JSON object with the label, cosine similarity scores and matched terms. Use a local file for private text to avoid putting it in shell history.

## How the model works

1. Tokenize English words, remove common words and mark the next content word after a negation.
2. Learn inverse document frequencies from [40 original teaching examples](examples.csv). Give repeated words logarithmic term weights.
3. Normalize each training vector and compute a unit-length centroid for each emotion.
4. Compare the passage with each centroid using cosine similarity. Return **uncertain** when the best score is below 0.10 or its lead over the runner-up is below 0.04.

These thresholds are illustrative. Scores are similarities, not probabilities. The sample is too small for a reliable accuracy estimate. The tests check implementation behavior and do not measure generalization. Neutral text, sarcasm, mixed feelings and unfamiliar words can lead to misleading results. Do not use the output to assess someone's mental health.

## Train on your own examples

Create a UTF-8 CSV with the header `label,text`, lowercase English labels and at least two classes. Quote text containing commas. Use only material you have permission to share.

```sh
python emotion.py --data my_examples.csv "Today was wonderful"
python emotion.py --data my_examples.csv --export web/model.js
```

The export replaces the demo weights. It contains vocabulary from your examples, so keep private training material and its exports out of public commits. To restore the default model, run `python emotion.py --export web/model.js`. If you change the bundled data, regenerate the model and update the demo and tests together.

## About this implementation

This is a new educational baseline. It contains no original college dataset, original trained model or historical performance claims. The project code and bundled examples are available under the [MIT licence](LICENSE).

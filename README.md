# Fake news classifier

[![CI](https://github.com/shxamill/fake_news/actions/workflows/ci.yml/badge.svg)](https://github.com/shxamill/fake_news/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A text classifier that scores 98.99% on its test set, and an app that shows why that number is misleading.

Paste an article and the app shows the score and the words that decided it. The model is TF-IDF with logistic regression, trained with scikit-learn on the ISOT fake news dataset.

You can also try the classifier in the browser on [my portfolio](https://shxamill.vercel.app).

## What the accuracy hides

The model reached 98.99% accuracy on 8,978 test articles. When I looked at its weights, the strongest clue was not about truth at all. It was the word **"reuters"**, with a weight of 24.4. The next strongest, "said", has 17.2.

The dataset explains it. Its real articles come from Reuters, and nearly all of them open with a line such as "WASHINGTON (Reuters)". The fake ones almost never do. A [2026 study of the same dataset](https://e-journal.hamzanwadi.ac.id/index.php/edumatic/article/view/37418) found the tag in about 99.2% of real articles and 0.04% of fake ones, so a one-line rule reaches about 99.6% there.

So the model mostly learned to recognise a news agency's house style. This is called data leakage, and a random train/test split can't reveal it, because the clue is in both halves.

The app makes it easy to see. This claim about the moon landing is false both times. Adding "WASHINGTON (Reuters) -" to the start lifts its score from 21% to 94%:

| The claim | The same claim, with a Reuters dateline |
| --- | --- |
| ![The false claim scores 21%](docs/without-reuters.png) | ![The same false claim scores 94% once Reuters is added](docs/with-reuters.png) |

A test in `tests/test_classifier.py` records this behaviour.

**Next step:** remove the agency tag, train again, and test on articles from other sources.

## Run it

You need Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/app.py
```

Run the tests:

```bash
python -m pip install pytest
python -m pytest
```

## Privacy

The classifier runs on your computer. "Also ask a chatbot" is off by default. If you turn it on, your text is sent to DuckDuckGo, Wikipedia and pollinations.ai, so don't use it for anything private.

## Limits

- It does not check facts, as the moon landing example shows. A high score means the writing resembles the real articles it was trained on.
- It was trained on English news, mostly politics and world news. Other topics and short posts score poorly.
- The chatbot's opinion can be wrong. The app shows the search results it was given so you can check.

## Files

| Path | What it holds |
| --- | --- |
| `app/app.py` | The Streamlit page |
| `app/classifier.py` | Cleaning, scoring and word contributions |
| `model/` | The trained model and vectorizer |
| `notebooks/` | Data preparation and training |
| `tests/` | Tests for the classifier |

Only load pickle files you trust, because loading one can run code.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under the [MIT License](LICENSE). This began as a TCS iON industry project.

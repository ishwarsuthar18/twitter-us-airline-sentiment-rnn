# ✈️ Twitter Airline Sentiment Analysis

Classify airline tweets as **negative**, **neutral**, or **positive** with a Simple RNN trained on the Twitter US Airline Sentiment Dataset.

## Streamlit demo

Choose a sample tweet or enter your own.

![Streamlit app with a sample tweet selector and tweet input](docs/streamlit-input.jpg)

The app shows the predicted sentiment and the scores for all three classes.

![Positive prediction for the helpful crew example with negative, neutral, and positive scores](docs/streamlit-prediction.jpg)

## Run the Streamlit app

Use Python 3.11 with the project's TensorFlow 2.15 dependency. From the repository root, run these commands in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python -m streamlit run app.py
```

Paste a tweet or select an example, then choose **Analyze sentiment**. The app displays the predicted label and all three class scores. It uses the model and tokenizer in `saved_models/`, so you can run it without training.

For terminal predictions, run `python -m src.predict`.

## Model and evaluation

The pipeline cleans and lemmatizes the text, converts it to token IDs, and pads or truncates the sequence to 40 tokens. An embedding layer feeds a Simple RNN, followed by a dense layer with a three-class softmax.

The saved [classification report](outputs/classification_report.txt) records 74% accuracy on 2,887 examples and an F1 score of 0.53 for the neutral class. The training script also uses that split for validation, so these figures describe performance on the validation split.

See the [confusion matrix](outputs/confusion_matrix.png) for the breakdown by class.

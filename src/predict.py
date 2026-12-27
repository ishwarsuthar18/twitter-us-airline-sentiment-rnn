import pickle
from pathlib import Path

if __package__:
    from .preprocessing.clean import clean_text, language_resources
else:
    from preprocessing.clean import clean_text, language_resources

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "saved_models" / "rnn_model.keras"
TOKENIZER_PATH = ROOT / "saved_models" / "tokenizer.pkl"
MAX_LENGTH = 40
LABELS = ("Negative", "Neutral", "Positive")


class UnclassifiableTweet(ValueError):
    """The tweet contains no usable model tokens."""


class SentimentPredictor:
    def __init__(self):
        from tensorflow.keras.models import load_model

        MODEL_PATH.stat()
        with TOKENIZER_PATH.open("rb") as file:
            self.tokenizer = pickle.load(file)
        self.model = load_model(MODEL_PATH, compile=False)
        language_resources()

    def predict(self, text):
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        cleaned = clean_text(text)
        if not cleaned:
            raise UnclassifiableTweet("Enter a tweet with words the model can analyze.")
        sequence, = self.tokenizer.texts_to_sequences([cleaned])
        unknown_id = self.tokenizer.word_index.get(self.tokenizer.oov_token)
        if not any(token != unknown_id for token in sequence[:MAX_LENGTH]):
            raise UnclassifiableTweet("The model did not recognize any words in this tweet.")
        padded = pad_sequences(
            [sequence], maxlen=MAX_LENGTH, padding="post", truncating="post"
        )
        scores = self.model(padded, training=False).numpy()[0]
        return dict(zip(LABELS, map(float, scores), strict=True))


def main():
    print("Tweet Sentiment Prediction")
    print("Type 'exit' to quit.")
    try:
        predictor = SentimentPredictor()
        while True:
            tweet = input("Enter Tweet: ")
            if tweet.strip().lower() == "exit":
                break
            try:
                scores = predictor.predict(tweet)
            except UnclassifiableTweet as error:
                print(error)
                continue
            label = max(scores, key=scores.get)
            print(f"Prediction: {label} ({scores[label]:.2%})")
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
    except LookupError:
        raise SystemExit("Run: python -m nltk.downloader stopwords wordnet")


if __name__ == "__main__":
    main()

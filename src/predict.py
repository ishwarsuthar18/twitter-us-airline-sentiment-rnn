import pickle
import re
import string

import nltk
import tensorflow as tf
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Configuration

MODEL_PATH = "saved_models/rnn_model.keras"
TOKENIZER_PATH = "saved_models/tokenizer.pkl"

MAX_LENGTH = 40

# NLTK Resources

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# Clean Text

def clean_text(text):

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"\d+", "", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\s+", " ", text).strip()
    words = []
    for word in text.split():
        if word not in stop_words:
            words.append(
                lemmatizer.lemmatize(word)
            )
    return " ".join(words)

# Load Model
print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)
# Load Tokenizer
print("Loading tokenizer...")

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

# Labels

labels = {
    0: "Negative 😞",
    1: "Neutral 😐",
    2: "Positive 😊"
}
# Prediction Loop
print("\nTweet Sentiment Prediction")
print("Type 'exit' to quit.\n")

while True:

    tweet = input("Enter Tweet: ")

    if tweet.lower() == "exit":
        print("Goodbye!")
        break

    cleaned = clean_text(tweet)

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )

    predicted_class = prediction.argmax(axis=1)[0]

    confidence = prediction[0][predicted_class] * 100

    print("\nPrediction :", labels[predicted_class])
    print(f"Confidence : {confidence:.2f}%\n")
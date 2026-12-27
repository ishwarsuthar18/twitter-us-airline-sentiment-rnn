import logging

import streamlit as st

from src.predict import SentimentPredictor, UnclassifiableTweet

EXAMPLES = {
    "Delayed flight": "@Airline My flight was delayed again and nobody could tell me why.",
    "Flight status": "@Airline What time does flight 421 land in Denver?",
    "Helpful crew": "@Airline Your crew went out of their way to help us. Thank you!",
}
ICONS = {"Negative": "🔴", "Neutral": "🟡", "Positive": "🟢"}


@st.cache_resource
def load_predictor():
    return SentimentPredictor()


def use_example():
    example = st.session_state.example
    if example is not None:
        st.session_state.tweet = EXAMPLES[example]


st.set_page_config(page_title="Airline Sentiment", page_icon="✈️")
st.title("✈️ Airline Sentiment")
st.write("Classify an airline tweet as negative, neutral, or positive using the trained RNN.")

st.selectbox(
    "Try an example", list(EXAMPLES), index=None, key="example",
    placeholder="Choose a sample tweet", on_change=use_example,
)
tweet = st.text_area("Airline tweet", key="tweet", height=140, max_chars=1000,
                     placeholder="Paste an airline tweet here.")
if st.button("Analyze sentiment", type="primary"):
    if not tweet.strip():
        st.warning("Enter a tweet to analyze.")
        st.stop()
    try:
        with st.spinner("Analyzing tweet…"):
            scores = load_predictor().predict(tweet)
    except UnclassifiableTweet as error:
        st.warning(str(error))
        st.stop()
    except LookupError:
        st.error("Install the language data with `python -m nltk.downloader stopwords wordnet`.")
        st.stop()
    except FileNotFoundError as error:
        st.error(f"Missing model artifact: {error.filename}")
        st.stop()
    except Exception:
        logging.exception("Sentiment inference failed")
        st.error("The model could not run. Check the server logs for details.")
        st.stop()

    label = max(scores, key=scores.get)
    st.metric("Predicted sentiment", f"{ICONS[label]} {label}")
    for name, score in scores.items():
        st.progress(score, text=f"{name} · {score:.1%}")
    st.caption("These scores are the model's softmax outputs for this tweet.")

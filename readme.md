# ✈️ Twitter Airline Sentiment Analysis using Simple RNN

A deep learning-based Natural Language Processing (NLP) project that
classifies airline-related tweets into three sentiment categories:

- 🔴 Negative
- 🟡 Neutral
- 🟢 Positive

The project uses the **Twitter US Airline Sentiment Dataset** and a
**Simple Recurrent Neural Network (RNN)** with an Embedding Layer.

---

## 📌 Project Overview

Social media platforms contain a large amount of user feedback.
Understanding the sentiment behind this feedback can help companies
identify customer satisfaction, complaints, and overall public opinion.

This project builds an end-to-end sentiment analysis pipeline that takes
a raw tweet and predicts whether the sentiment is:

```text
Negative
Neutral
Positive




###pipeline--- raw->text cleaning->tokenisation->sequance conversation ->padding->embedding layer->simple rnn->dense layer->softmax-> sentiment prediction
import urllib.parse
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

from classifier import load_model, score

st.set_page_config(page_title="Fake news classifier", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


def find_context(text):
    """Look for related news and Wikipedia pages. Either source may fail."""
    lines = []
    try:
        from ddgs import DDGS

        lines += [f"- {r['title']}: {r['body']}" for r in DDGS().news(text[:300], max_results=5)]
    except Exception:
        pass
    try:
        import wikipedia

        for title in wikipedia.search(text[:300], results=2):
            try:
                lines.append(f"- Wikipedia, {title}: {wikipedia.summary(title, sentences=3, auto_suggest=False)}")
            except Exception:
                pass
    except Exception:
        pass
    return "\n".join(lines)


def ask_chatbot(text, context):
    prompt = (
        f"Today is {datetime.now():%B %d, %Y}. Assess the statement below using the search results. "
        "Say which result supports your answer. If the results don't settle it, say so. "
        f"\n\nSearch results:\n{context or 'None found.'}\n\nStatement: {text}"
    )
    reply = requests.get("https://text.pollinations.ai/" + urllib.parse.quote(prompt, safe=""), timeout=30)
    reply.raise_for_status()
    return reply.text.strip()


st.title("Fake news classifier")
st.write(
    "Paste a news article to see how the model scores it, and which words decided the score. "
    "The model compares writing style with its training articles. It does not check facts."
)

text = st.text_area("News article", height=140)
second_opinion = st.checkbox(
    "Also ask a chatbot",
    help="Sends your text to DuckDuckGo, Wikipedia and pollinations.ai. Leave this off for anything private.",
)

if st.button("Score article", type="primary"):
    if not text.strip():
        st.warning("Paste an article first.")
        st.stop()

    probability, words = score(text, *get_model())
    if not words:
        st.warning("None of these words are in the model's vocabulary, so it can't score this text.")
    else:
        st.metric("Resembles the real training articles", f"{probability:.0%}")
        st.subheader("Words that decided the score")
        table = pd.DataFrame(words, columns=["Word", "Push"]).set_index("Word")
        st.bar_chart(table, horizontal=True, sort=False, x_label="", y_label="Pushes towards fake (left) or real (right)")
        if any(word == "reuters" for word, _ in words):
            st.info(
                "“Reuters” is the model's strongest clue. Nearly every real article in its training data "
                "came from Reuters, so the word alone raises the score. Remove it and score again."
            )

    if second_opinion:
        with st.spinner("Searching and asking the chatbot"):
            context = find_context(text)
            try:
                answer = ask_chatbot(text, context)
            except requests.RequestException:
                answer = None
        st.subheader("Chatbot opinion")
        if answer:
            st.write(answer)
            st.caption("Written by a public chatbot from the search results below. It can be wrong, so check the sources.")
        else:
            st.error("The chatbot didn't respond. Try again in a minute.")
        with st.expander("Search results it was given"):
            st.text(context or "No results found.")


import streamlit as st
import joblib
import re
import nltk
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load saved model and vectorizer
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "logistic_regression_lemma.pkl")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer_lemma.pkl")
semantic_model = joblib.load(MODEL_DIR / "semantic_model.pkl")
news_embeddings = joblib.load(MODEL_DIR / "news_embeddings.pkl")
similarity_df = joblib.load(MODEL_DIR / "similarity_df.pkl")
kmeans = joblib.load(MODEL_DIR / "news_topic_kmeans.pkl")

# NLP preprocessing tools
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"no", "not", "nor"}
lemmatizer = WordNetLemmatizer()

label_map = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

emoji_map = {
    "World": "🌍",
    "Sports": "🏏",
    "Business": "📈",
    "Sci/Tech": "💻"
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

# Page configuration
st.set_page_config(
    page_title="NewsLens AI",
    page_icon="📰",
    layout="wide"
)

# App heading
st.title("📰 NewsLens AI")
st.subheader("AI-Powered News Classification")
st.write(
    "Discover the category of a news article using Machine Learning."
)

st.divider()

# User input
st.markdown("### ✍️ Enter your news article")

news = st.text_area(
    "Paste your news article below:",
    height=180,
    placeholder="Example: The government announced new economic policies..."
)

# Prediction
if st.button("🔍 Classify News", use_container_width=True):

    if len(news.strip()) < 10:
        st.warning("Please enter a longer news article.")

    else:
        cleaned_text = preprocess_text(news)
        vector = vectorizer.transform([cleaned_text])

        prediction = model.predict(vector)[0]
        category = label_map[prediction]

        probabilities = model.predict_proba(vector)[0]
        confidence = max(probabilities) * 100
        # Explainable AI
        feature_names = vectorizer.get_feature_names_out()
        article_features = vector.toarray()[0]

        contributions = article_features * model.coef_[prediction]

        active_indices = np.where(
       (article_features > 0) & (contributions > 0)
        )[0]

        top_indices = active_indices[
        np.argsort(contributions[active_indices])[::-1]
        ][:5]
        st.markdown("### 🔍 Why this prediction?")
        for idx in top_indices:
         st.write(
        f"• **{feature_names[idx]}** "
        f"(Impact: {contributions[idx]:.3f})"
    )
                
        st.divider()
        st.markdown("### 🎯 Prediction Result")

        st.success(
            f"{emoji_map[category]} Predicted Category: {category}"
        )

        st.metric("Model Confidence", f"{confidence:.2f}%")

        st.markdown("### 📊 Category-wise Scores")

        for index, probability in enumerate(probabilities):
            name = label_map[index]
            score = float(probability)

            st.write(f"{emoji_map[name]} {name}: {score * 100:.2f}%")
            st.progress(score)

        st.caption(
            "Confidence scores are model estimates, not guarantees "
            "that the prediction is correct."
        )
        st.divider()

        st.markdown("### 💡 Understanding Your Prediction")

        if   confidence >= 80:
                st.success("High confidence: Strong signals found.")
        elif confidence >= 60:
                st.info("Moderate confidence: Some uncertainty remains.")
        else:
                st.warning("Low confidence: Please review this prediction.")

        # Similar News Finder
        from sklearn.metrics.pairwise import cosine_similarity

        st.divider()
        st.markdown("### 📰 Similar News Articles")

        query_embedding = semantic_model.encode(
            [news],
            convert_to_numpy=True
        )

        similarity_scores = cosine_similarity(
            query_embedding,
            news_embeddings
        )[0]

        top_indices = np.argsort(similarity_scores)[::-1][:5]

        similar_results = similarity_df.iloc[top_indices][
            ["text", "label"]
        ].copy()

        category_map = {
            0: "World",
            1: "Sports",
            2: "Business",
            3: "Sci/Tech"
        }

        similar_results["category"] = (
            similar_results["label"].map(category_map)
        )

        similar_results["similarity_score"] = [
            round(float(similarity_scores[i]) * 100, 2)
            for i in top_indices
        ]

        st.dataframe(
            similar_results[
                ["category", "similarity_score", "text"]
            ],
            use_container_width=True
        )

# Duplicate News Detection
st.divider()
st.markdown("### 🔍 Duplicate News Detection")

st.write("Check whether this news article already exists in our dataset.")
if st.button("Check Duplicate News"):
    if len(news.strip()) < 10:
        st.warning("Please enter a longer news article.")
    else:
        from sklearn.metrics.pairwise import cosine_similarity

        duplicate_query_embedding = semantic_model.encode(
            [news],
            convert_to_numpy=True
        )

        duplicate_scores = cosine_similarity(
            duplicate_query_embedding,
            news_embeddings
        )[0]

        highest_score = float(max(duplicate_scores) * 100)

        if highest_score >= 90:
            st.error(
                f"Possible duplicate found! Similarity: {highest_score:.2f}%"
            )
        else:
            st.success(
                f"No close duplicate found. "
                f"Highest similarity: {highest_score:.2f}%"
            )

# News Trend Analysis
st.divider()
st.markdown("### 📊 News Trend Analysis")
st.write("Explore the most common news categories in our dataset.")

trend_counts = similarity_df["label"].map(label_map).value_counts()

st.bar_chart(trend_counts)  

st.markdown("### 🔥 Top Trending Keywords")

from sklearn.feature_extraction.text import CountVectorizer
selected_category = st.selectbox(
    "Choose a news category",
    ["All", "World", "Sports", "Business", "Sci/Tech"]
)
if selected_category == "All":
    filtered_df = similarity_df
else:
    filtered_df = similarity_df[
        similarity_df["label"].map(label_map) == selected_category
    ]

keyword_vectorizer = CountVectorizer(
    stop_words="english",
    max_features=15
)

keyword_matrix = keyword_vectorizer.fit_transform(
    filtered_df["text"]
)

keyword_counts = keyword_matrix.sum(axis=0).A1

keywords = keyword_vectorizer.get_feature_names_out()

top_keywords = pd.Series(
    keyword_counts,
    index=keywords
).sort_values(ascending=False)

st.bar_chart(top_keywords)

# Similar News Finder
st.divider()
st.markdown("## 📰 Similar News Finder")
st.write("Find news articles related to your topic.")

search_news = st.text_area(
    "Enter a news article to find similar news:",
    height=120,
    key="similar_news_input"
)
if st.button("🔎 Find Similar News"):
    if len(search_news.strip()) < 10:
        st.warning("Please enter a longer news article.")
    else:
        st.write("Searching for similar news articles...")

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        with st.spinner("Finding similar articles..."):
                news_texts = similarity_df["text"].fillna("").astype(str)

                tfidf = TfidfVectorizer(
                    stop_words="english",
                    max_features=20000
                )

                news_matrix = tfidf.fit_transform(news_texts)

                query_vector = tfidf.transform([search_news])

                similarity_scores = cosine_similarity(
                    query_vector, news_matrix
                ).flatten()

                top_indices = similarity_scores.argsort()[-5:][::-1]

                st.subheader("Top 5 Similar News Articles")

                found = False

                for index in top_indices:
                    score = similarity_scores[index]

                    if score > 0.10:
                        found = True
                        article = similarity_df.iloc[index]

                        st.write("**Category:**",
                                 label_map[article["label"]])
                        st.write("**Similarity:**",
                                 f"{score * 100:.2f}%")
                        st.write(article["text"])
                        st.divider()

                if not found:
                    st.info("No similar articles found.")

# Duplicate News Detector
st.divider()
st.markdown("## 🔁 Duplicate News Detector")
st.write("Check whether two news articles contain duplicate information.")
news_1 = st.text_area(
    "Enter First News Article:",
    height=120,
    key="duplicate_news_1"
)

news_2 = st.text_area(
    "Enter Second News Article:",
    height=120,
    key="duplicate_news_2"
)
if st.button("🔍 Check Duplicate News"):
    if len(news_1.strip()) < 10 or len(news_2.strip()) < 10:
        st.warning("Please enter both news articles.")
    else:
        embedding_1 = semantic_model.encode([news_1])
        embedding_2 = semantic_model.encode([news_2])

        similarity = cosine_similarity(
            embedding_1, embedding_2
        )[0][0]

        similarity_percent = similarity * 100
        st.write(f"Similarity Score: {similarity_percent:.2f}%")

        if similarity >= 0.80:
                st.error("⚠️ These articles are highly similar. Possible duplicate news.")
        elif similarity >= 0.50:
                st.warning("These articles are moderately similar.")
        else:
                st.success("These articles appear to be different.")


# Topic Explorer
st.divider()
st.header("🧠 Topic Explorer")

topic_assignments = kmeans.predict(news_embeddings)

topic_df = similarity_df.copy()
topic_df["topic_cluster"] = topic_assignments
topic_names = {
    0: "Technology & Digital Media",
    1: "Politics & International Affairs",
    2: "American Sports",
    3: "International Sports",
    4: "Business & Financial Markets",
    5: "Conflicts & World Events",
    6: "Media, Banking & Companies",
    7: "Space & Science"
}

selected_topic = st.selectbox(
    "Select a topic",
    ["All Topics"] + [topic_names[i] for i in range(kmeans.n_clusters)]
)

if selected_topic == "All Topics":
    display_df = topic_df
else:
    topic_number = next(
        key for key, value in topic_names.items()
        if value == selected_topic
    )
    display_df = topic_df[
        topic_df["topic_cluster"] == topic_number
    ]

st.write(f"Articles found: {len(display_df)}")

st.dataframe(
    display_df[["text", "topic_cluster"]].head(10),
    use_container_width=True
)

# Similar News Finder
st.header("🔎 Similar News Finder")

search_query = st.text_area(
    "Enter a news topic or article:",
    key="similar_news_query"
)

if st.button("Find Similar News"):
    if search_query.strip():
        query_embedding = semantic_model.encode([search_query])

        similarity_scores = cosine_similarity(
            query_embedding, news_embeddings
        )[0]

        top_indices = np.argsort(similarity_scores)[::-1][:5]

        results = similarity_df.iloc[top_indices].copy()
        results["Similarity Score"] = (
            similarity_scores[top_indices] * 100
        ).round(2)

        st.dataframe(
            results[["text", "Similarity Score"]],
            use_container_width=True
        )
    else:
        st.warning("Please enter a news article or topic.")

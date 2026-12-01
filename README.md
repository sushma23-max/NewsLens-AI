# NewsLens AI 📰

**An AI-powered news analysis application using Machine Learning and Natural Language Processing.**
## Project Architecture

![NewsLens AI Architecture](mermaid-diagram.png)
## Project Overview
NewsLens AI classifies news articles into categories, finds semantically similar news, detects duplicate-like articles, explores topics, and analyzes news trends.

## Features
- **News Classification:** Classifies articles into World, Sports, Business, and Sci/Tech.
- **Similar News Finder:** Finds related articles using semantic similarity.
- **Duplicate News Detector:** Measures similarity between two news articles.
- **Topic Explorer:** Groups articles into topics using K-Means clustering.
- **News Trend Analysis:** Explores category-wise news trends.
- **Trending Keywords:** Identifies frequently occurring keywords.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- TF-IDF
- Logistic Regression
- Sentence Transformers
- Cosine Similarity
- K-Means Clustering
- Streamlit

## Dataset
AG News dataset from Hugging Face, containing four news categories:
1. World
2. Sports
3. Business
4. Sci/Tech

## Machine Learning Results
The best classification model in this project was Logistic Regression using TF-IDF features with lemmatized text.

- Accuracy: **91.99%**
- Macro F1-score: **91.97%**

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
```text
AG_News_Classification/
├── app.py
├── requirements.txt
├── data/
├── models/
├── notebooks/
└── .gitignore
```

## Future Improvements
- Improve topic clustering quality.
- Evaluate semantic similarity thresholds on more examples.
- Add support for more news categories.
- Add live demo link and application screenshots.

## Author
Developed as a Machine Learning and NLP portfolio project.

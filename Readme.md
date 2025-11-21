 🗣️ Voice of Customer Engine (NLP & Sentiment Analysis)

![Negative Reviews Word Cloud](negative_reviews_cloud.png)

 📖 Overview
This project is a Natural Language Processing (NLP) engine designed to extract actionable business intelligence from unstructured customer reviews.

Using the Olist E-Commerce dataset, this tool analyzes thousands of text reviews to determine customer sentiment and visualizes the root causes of dissatisfaction using sophisticated text mining techniques.

 🔍 Key Findings
The analysis revealed that the majority of negative sentiment is driven by Logistics, not Product Quality.
 Top Negative Keywords: "Chegou" (Arrived), "Dia" (Day), "Ainda" (Yet), "Aguardando" (Waiting).
 Insight: Customers are primarily complaining about delivery delays and missing packages.

 🛠️ Tech Stack
 Python: Core logic.
 NLTK (VADER): Valence Aware Dictionary and sEntiment Reasoner for sentiment scoring.
 WordCloud: For visual text mining.
 Matplotlib: For plotting and visualization.
 Pandas: For data manipulation.

 ⚙️ How it Works
1.  Data Loading: Loads raw CSV data containing Portuguese customer reviews.
2.  Preprocessing: Cleans text by removing punctuation, casing, and standard Portuguese stopwords (plus custom domain-specific stopwords like "product" or "store").
3.  Sentiment Scoring: Uses VADER to assign a compound sentiment score (-1 to +1) to every review.
4.  Visualization: Filters for only "Negative" reviews and generates a Word Cloud to surface the most frequent complaint terms.

 🚀 How to Run
1.  Get the Data: Download the [Olist E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place `olist_order_reviews_dataset.csv` in the root folder.
2.  Install Dependencies: `pip install -r requirements.txt`
3.  Run the Analysis:
    ```bash
    python analyze_reviews.py
    ```
    Output: The script will print sentiment statistics to the console and generate `negative_reviews_cloud.png`.
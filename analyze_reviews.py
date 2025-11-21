import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re

# --- CONFIGURATION ---
DATA_FILE = 'olist_order_reviews_dataset.csv'

# --- 1. SETUP NLP TOOLS ---
print("--- Downloading NLP Dictionaries ---")
# VADER lexicon: The dictionary of "good" and "bad" words
nltk.download('vader_lexicon')
# Stopwords: Boring words like "the", "is", "and" that we want to ignore
nltk.download('stopwords')

# --- 2. LOAD DATA ---
print(f"--- Loading {DATA_FILE} ---")
df = pd.read_csv(DATA_FILE)

# Drop rows where there is no text review
df = df.dropna(subset=['review_comment_message'])

# Let's use a sample of 5,000 reviews to speed up processing if the file is huge
# (Remove .head(5000) if you want to process everything, but it might take a minute)
df = df.head(5000).copy()

print(f"Analyzing {len(df)} text reviews...")

# --- 3. SENTIMENT ANALYSIS (VADER) ---
print("--- Calculating Sentiment Scores ---")
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    # Polarity scores returns a dictionary: {'neg': 0.0, 'neu': 0.4, 'pos': 0.6, 'compound': 0.5}
    # Compound score is the overall sentiment (-1 to +1)
    return analyzer.polarity_scores(str(text))['compound']

df['sentiment_score'] = df['review_comment_message'].apply(get_sentiment)

# Categorize: Positive, Neutral, Negative
def categorize(score):
    if score >= 0.05: return 'Positive'
    if score <= -0.05: return 'Negative'
    return 'Neutral'

df['sentiment_category'] = df['sentiment_score'].apply(categorize)

print("\nSentiment Breakdown:")
print(df['sentiment_category'].value_counts(normalize=True) * 100)

# --- 4. CLEAN TEXT FOR WORD CLOUD ---
# To find "topics", we need to remove punctuation and Portuguese stopwords
stop_words = set(stopwords.words('portuguese')) # The dataset is Brazilian!
stop_words.update(['produto', 'entregue', 'entrega', 'prazo', 'loja', 'comora', 'recebi', 'veio']) # Add custom filler words

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    words = text.split()
    # Keep only words that are NOT stopwords
    meaningful_words = [w for w in words if w not in stop_words]
    return " ".join(meaningful_words)

# --- 5. VISUALIZE: NEGATIVE WORD CLOUD ---
print("--- Generating Negative Word Cloud ---")
# We only care about what unhappy customers are saying
negative_reviews = df[df['sentiment_category'] == 'Negative']['review_comment_message']
clean_negative_text = " ".join(negative_reviews.apply(clean_text))

# Generate the cloud
wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(clean_negative_text)

# Plot it
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Top Words in Negative Reviews')
plt.tight_layout()

# Save to file
output_file = 'negative_reviews_cloud.png'
plt.savefig(output_file)
print(f"Success! Word Cloud saved to {output_file}")
plt.show()
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

negation_words = {"not", "no", "nor", "never", "none", "neither", "cannot"}
stop_words = set(stopwords.words('english')) - negation_words

lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]
    return ' '.join(tokens)


df = pd.read_csv('twitter_training.csv', header=None,
                names=['tweet_id', 'entity', 'sentiment', 'text'])

df = df[df['sentiment'] != 'Irrelevant']
df = df.dropna(subset=['text'])

print("Cleaning text... this may take a minute")
df['clean_text'] = df['text'].apply(clean_text)

df = df[df['clean_text'].str.strip() != '']

print(df[['text', 'clean_text', 'sentiment']].head(10))
print("\nFinal shape after preprocessing:", df.shape)
print("\nSentiment distribution:")
print(df['sentiment'].value_counts())

df.to_csv('cleaned_data.csv', index=False)
print("\nSaved cleaned data to cleaned_data.csv")

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical

# IMPORTURI PENTRU AZURE
from azure.core.credentials import AzureKeyCredential
from azure.ai.textanalytics import TextAnalyticsClient

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

#cheile de la azure
AZURE_KEY = "4r4v9SFPC9KRNL5vb8RDQubvqhEZV2Hl25WLLJcpffqPpLOf7heRJQQJ99CEACgEuAYXJ3w3AAAaACOGTUeR"
AZURE_ENDPOINT = "https://lab8aii.cognitiveservices.azure.com/"

def analyze_sentiment_azure(text):
    try:
        credential = AzureKeyCredential(AZURE_KEY)
        client = TextAnalyticsClient(endpoint=AZURE_ENDPOINT, credential=credential)
        
        response = client.analyze_sentiment(documents=[text])[0]
        print("\nRezultat Azure Text Analytics")
        print(f"Sentiment detectat de Azure: {response.sentiment}")
        print(f"Scoruri: Pozitiv={response.confidence_scores.positive:.2f}, Neutru={response.confidence_scores.neutral:.2f}, Negativ={response.confidence_scores.negative:.2f}")
    except Exception as e:
        print("\n[Eroare Azure] Nu am putut interoga API-ul. Asigură-te că ai pus cheia și endpoint-ul corecte.")
        # print(e)

#2 preprocesare si caracteristici
def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    words = text.split()
    cleaned_words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(cleaned_words)

def extract_extra_features(df, text_column='Text'):
    # Extragem features extra: lungime, nr cuvinte, semne de exclamare
    df_copy = df.copy()
    df_copy['len'] = df_copy[text_column].apply(len)
    df_copy['word_count'] = df_copy[text_column].apply(lambda x: len(str(x).split()))
    df_copy['has_exclamation'] = df_copy[text_column].apply(lambda x: 1 if '!' in str(x) else 0)
    return df_copy[['len', 'word_count', 'has_exclamation']].values

# Incarcare date
data = pd.read_csv('reviews_mixed.csv')
data['Cleaned_Text'] = data['Text'].apply(preprocess_text)

X = data['Cleaned_Text']
y = data['Sentiment']

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_final = to_categorical(y_encoded)

# Extragere caracteristici TF-IDF 
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(X).toarray()

# Extragere caracteristici extra 
extra_feats = extract_extra_features(data, 'Text')

# Combinam TF-IDF cu caracteristicile extra 
X_combined = np.hstack((X_tfidf, extra_feats))

# Dimensiunea inputului bazata pe caracteristicile combinate
input_dim = X_combined.shape[1]


# 3. aci antrenez modelu cu ANN
X_train, X_test, y_train, y_test = train_test_split(X_combined, y_final, test_size=0.2, random_state=42)

model = Sequential([
    Input(shape=(input_dim,)),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(y_final.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)


# 4 testarea c7 mesaj sopecific
mesaj_nou = "By choosing a bike over a car, I’m reducing my environmental footprint. Cycling promotes eco-friendly transportation, and I’m proud to be part of that movement."

# A. Testare cu Azure
analyze_sentiment_azure(mesaj_nou)

# B. Testare cu ANN
mesaj_clean = preprocess_text(mesaj_nou)
mesaj_tfidf = tfidf.transform([mesaj_clean]).toarray()


df_mesaj_nou = pd.DataFrame({'Text': [mesaj_nou]})
extra_mesaj = extract_extra_features(df_mesaj_nou, 'Text')

# Combinam caracteristicile pentru mesajul nou
mesaj_combined = np.hstack((mesaj_tfidf, extra_mesaj))

predictie = model.predict(mesaj_combined, verbose=0)
clasa_index = np.argmax(predictie)
sentiment_final = label_encoder.inverse_transform([clasa_index])[0]

print("\nRezultat ANN Local")
print(f"Numar total caracteristici folosite (TF-IDF + Extra): {input_dim}")
print(f"Sentiment detectat de retea: {sentiment_final}")

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Acuratete set test: {acc:.2f}")

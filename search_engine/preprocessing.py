
import re
from functools import lru_cache
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Use locally installed NLTK data without forcing a network download at import time.
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    stop_words = set("a an the and or but if while of at by for with about against between into through during before after above below to from up down in out on off over under again further then once here there when where why how all any both each few more most other some such no nor not only own same so than too very can will just is are was were be been being have has had do does did this that these those it its i we you they he she them our your".split())
lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=25000)
def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    tokens = text.split()

    # Keep two-letter AI/ML tokens so acronyms remain searchable.
    tokens = [
        word for word in tokens
        if word not in stop_words and (len(word) > 2 or word in {"ai", "ml"})
    ]

    # Lemmatization
    try:
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
    except LookupError:
        pass

    return tokens


if __name__ == "__main__":

    sample = "Artificial Intelligence is transforming healthcare!"

    result = preprocess_text(sample)

    print("Original:", sample)
    print("Processed:", result)

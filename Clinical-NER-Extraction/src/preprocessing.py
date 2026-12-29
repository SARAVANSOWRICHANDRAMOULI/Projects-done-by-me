import re
import spacy

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    """
    Cleans raw medical report text.
    """

    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text

def split_sentences(text):
    """
    Splits the medical report into sentences.
    """

    doc = nlp(text)

    sentences = []

    for sentence in doc.sents:
        sentences.append(sentence.text)

    return sentences

def tokenize_text(text):
    """
    Tokenizes the medical report into words.
    """

    doc = nlp(text)

    tokens = []

    for token in doc:
        tokens.append(token.text)

    return tokens

def get_pos_tags(text):
    """
    Returns POS tags for each token.
    """

    doc = nlp(text)

    pos_tags = []

    for token in doc:
        pos_tags.append(
            {
                "Token": token.text,
                "POS": token.pos_,
                "Description": token.tag_
            }
        )

    return pos_tags
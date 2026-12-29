from transformers import pipeline

# Biomedical NER model
MODEL_NAME = "d4data/biomedical-ner-all"

# Load the model only once
ner_pipeline = pipeline(
    "ner",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    aggregation_strategy="simple"
)


def extract_entities(text):
    """
    Extract medical entities from text.
    """

    entities = ner_pipeline(text)

    return entities
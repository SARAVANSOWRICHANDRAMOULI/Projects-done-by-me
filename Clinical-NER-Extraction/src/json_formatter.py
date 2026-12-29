"""
json_formatter.py

Formats the cleaned Medical NER output into a structured dictionary
for display in the Flask application.
"""

# Display names for the extracted entity types
DISPLAY_NAMES = {
    "Age": "👤 Patient Age",
    "Sex": "👤 Patient Sex",
    "History": "📜 Medical History",
    "Clinical_event": "📋 Clinical Events",
    "Sign_symptom": "❤️ Symptoms",
    "Disease_disorder": "🦠 Diseases",
    "Medication": "💊 Medications",
    "Dosage": "💊 Dosage",
    "Frequency": "⏰ Frequency",
    "Diagnostic_procedure": "🧪 Diagnostic Procedures",
    "Therapeutic_procedure": "🏥 Treatments",
    "Lab_value": "🧬 Laboratory Values",
    "Biological_structure": "🫀 Body Structures",
    "Date": "📅 Dates",
    "Duration": "⏳ Duration",
    "Severity": "⚠️ Severity",
    "Coreference": "🔗 References",
    "Detailed_description": "📝 Detailed Description",
}


def format_entities(entities):
    """
    Convert Medical NER output into a clean dictionary
    for displaying in the Flask application.
    """

    result = {}

    for entity in entities:

        entity_type = entity["entity_group"]
        entity_text = entity["word"].strip()

        # -------------------------------------
        # Merge BERT sub-word tokens
        # Example:
        # As + ##pirin -> Aspirin
        # -------------------------------------
        if entity_text.startswith("##"):

            display_name = DISPLAY_NAMES.get(entity_type, entity_type)

            if (
                display_name in result
                and len(result[display_name]) > 0
            ):
                result[display_name][-1] += entity_text[2:]

            continue

        # -------------------------------------
        # Clean formatting
        # -------------------------------------
        entity_text = entity_text.replace(" - ", "-")
        entity_text = entity_text.replace(" / ", "/")
        entity_text = entity_text.replace(" ' ", "'")

        entity_text = " ".join(entity_text.split())

        # -------------------------------------
        # Ignore tiny predictions
        # -------------------------------------
        if len(entity_text) < 3:
            continue

        display_name = DISPLAY_NAMES.get(entity_type, entity_type)

        if display_name not in result:
            result[display_name] = []

        # -------------------------------------
        # Remove duplicates
        # -------------------------------------
        if entity_text not in result[display_name]:
            result[display_name].append(entity_text)

    return result
def clean_entities(entities, text=None):
    """
    Clean and merge medical NER entities.

    Improvements:
    1. Normalizes spacing around punctuation.
    2. Removes duplicate predictions.
    3. Merges adjacent subword/entity fragments of the same type.
    4. Preserves original character offsets for evaluation.
    """

    cleaned = []

    # --------------------------------------------------
    # STEP 1: Basic cleaning
    # --------------------------------------------------

    for entity in entities:

        item = dict(entity)

        word = item.get("word", "").strip()

        word = word.replace(" - ", "-")
        word = word.replace(" / ", "/")
        word = word.replace(" ' ", "'")
        word = " ".join(word.split())

        item["word"] = word

        cleaned.append(item)

    # --------------------------------------------------
    # STEP 2: Sort by position in original text
    # --------------------------------------------------

    cleaned.sort(
        key=lambda x: (
            x.get("start", 0),
            x.get("end", 0)
        )
    )

    # --------------------------------------------------
    # STEP 3: Merge adjacent entities
    # --------------------------------------------------

    merged = []

    for entity in cleaned:

        if not merged:
            merged.append(entity)
            continue

        previous = merged[-1]

        same_type = (
            previous.get("entity_group")
            == entity.get("entity_group")
        )

        previous_end = previous.get("end", 0)
        current_start = entity.get("start", 0)

        # Characters between the two predictions
        gap = ""

        if text is not None:
            gap = text[previous_end:current_start]

        # Merge when:
        # - same entity type
        # - entities touch or are separated only by whitespace
        adjacent = (
            current_start <= previous_end
            or
            (
                current_start - previous_end <= 1
                and gap.strip() == ""
            )
        )

        if same_type and adjacent:

            new_start = min(
                previous.get("start", 0),
                entity.get("start", 0)
            )

            new_end = max(
                previous.get("end", 0),
                entity.get("end", 0)
            )

            previous["start"] = new_start
            previous["end"] = new_end

            # Reconstruct exact text from original document
            if text is not None:
                previous["word"] = text[new_start:new_end]
            else:
                previous["word"] = (
                    previous.get("word", "")
                    + entity.get("word", "")
                )

            # Keep the stronger confidence
            previous["score"] = max(
                previous.get("score", 0),
                entity.get("score", 0)
            )

        else:
            merged.append(entity)

    # --------------------------------------------------
    # STEP 4: Remove duplicates
    # --------------------------------------------------

    final_entities = []

    seen = set()

    for entity in merged:

        key = (
            entity.get("entity_group"),
            entity.get("start"),
            entity.get("end")
        )

        if key not in seen:

            seen.add(key)

            # Final text cleanup
            word = entity.get("word", "")
            word = word.replace(" - ", "-")
            word = word.replace(" / ", "/")
            word = word.replace(" ' ", "'")
            word = " ".join(word.split())

            entity["word"] = word

            final_entities.append(entity)

    return final_entities
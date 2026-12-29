import pandas as pd


def parse_annotation_file(annotation_file):
    """
    Reads a BRAT .ann file and extracts only entity annotations (T lines).

    Parameters
    ----------
    annotation_file : Path
        Path to the annotation file.

    Returns
    -------
    pandas.DataFrame
    """

    records = []

    with open(annotation_file, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            # Ignore everything except T lines
            if not line.startswith("T"):
                continue

            parts = line.split("\t")

            # Skip malformed lines
            if len(parts) < 3:
                continue

            annotation_id = parts[0]

            entity_info = parts[1].split()

            entity = entity_info[0]

            # Handle discontinuous entities
            # Example:
            # Disease 1368 1373;1386 1392
            span_text = " ".join(entity_info[1:])

            if ";" in span_text:
                continue

            start = int(entity_info[1])
            end = int(entity_info[2])

            text = parts[2]

            records.append(
                {
                    "ID": annotation_id,
                    "Entity": entity,
                    "Start": start,
                    "End": end,
                    "Text": text,
                }
            )

    return pd.DataFrame(records)
# ./process_text/preprocess.py

# Import necessary libraries
import re


# Method to preprocess texts (e.g., lowercasing, removing special characters)
def run(texts: list[str]) -> list[str]:
    """
    Purpose:
        Preprocess a list of texts by applying several transformations:
        - Convert to lowercase
        - Remove HTML tags and &nbsp;
        - Remove short label prefixes like "MCAT:", "MINAH20:", "Vision & Change Competency 2:"
          but preserve sentence-like prefixes like "Define the following terms:"
        - Remove leading section numbers like "18.1", "1.2", "3.4", "14-9", "28-4", "2.3.", etc.
        - Replace hyphens with a space
        - Replace '&' with 'and'
        - Replace variations of versus (e.g. vs vs. v v. versus) with 'and'
        - Remove extra spaces
    Args:
        texts (list[str]): List of input texts to preprocess
    Returns:
        list[str]: List of preprocessed texts
    """
    # Convert to lowercase
    postprocessed_texts = [text.lower() for text in texts]
    # Remove HTML tags and &nbsp;
    postprocessed_texts = [re.sub(r'<[^>]+>|&nbsp;', ' ', text) for text in postprocessed_texts]
    # Remove short label prefixes like "MCAT:", "MINAH20:", "Vision & Change Competency 2:"
    # but preserve sentence-like prefixes containing function words (e.g. "Define the following terms:")
    postprocessed_texts = [
        re.sub(r'^[a-z0-9&\s]+:\s*', '', text)
        if not re.match(r'^[a-z0-9&\s]*\b(the|a|an|of|for|in|on|at|to|and|or|following|these|this|those)\b[a-z0-9&\s]*:', text)
        else text
        for text in postprocessed_texts
    ]
    # Remove leading section numbers like "18.1", "14-9", "28-4", "2.3.", etc.
    postprocessed_texts = [re.sub(r'^\d+(?:[.\-]\d+)*\.?\s*[:\-]?\s*', '', text) for text in postprocessed_texts]
    # Replace hyphens with a space
    postprocessed_texts = [text.replace('-', ' ') for text in postprocessed_texts]
    # Replace '&' with 'and'
    postprocessed_texts = [text.replace('&', 'and') for text in postprocessed_texts]
    # Replace variations of versus (e.g. vs vs. v v. versus) with 'and'
    postprocessed_texts = [re.sub(r'\b(?:vs\.?|v\.?|versus)\b\.?', 'and', text) for text in postprocessed_texts]
    # Remove extra spaces
    postprocessed_texts = [re.sub(r'\s+', ' ', text).strip() for text in postprocessed_texts]

    return postprocessed_texts
# ./utils/process_text/_validate_texts.py

# Load libraries
from typing import Union

# Validate input texts
def run(texts: Union[str, list[str]]) -> None:
    """
    Purpose:
        Validate that the input texts are either a string or a list of strings.

    Args:
        texts (Union[str, list[str]]): Input text(s) to validate.
    Raises:
        ValueError: If the input is neither a string nor a list of strings.
    Returns:
        None
    """
    if not isinstance(texts, (str, list)):
        raise ValueError("Input must be a string or a list of strings.")
    if isinstance(texts, list) and not all(isinstance(text, str) for text in texts):
        raise ValueError("All elements in the list must be strings.")
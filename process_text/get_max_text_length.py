# ./utils/process_text/_get_max_text_length.py

# Method to compute the length of the longest text
def run(texts: list[str], buffer_length: int = 500) -> int:
    """
    Purpose:
        Compute the length of the longest text in a list and add a buffer length.
        This is useful for setting maximum lengths in text processing tasks, especially those involving NLP and transformer models.

    Args:
        texts (list[str]): A list of text strings to evaluate.
        buffer_length (int, optional): An additional length to add to the maximum text length. Defaults to 500.
    Returns:
        int: The length of the longest text plus the buffer length.
    """
    return max(len(text) for text in texts) + buffer_length
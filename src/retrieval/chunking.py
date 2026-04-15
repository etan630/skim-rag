def simple_chunk_text(text: str, chunk_size_words: int = 200) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + chunk_size_words]) for i in range(0, len(words), chunk_size_words)]

import re


def chunk_text(text, chunk_size=700, overlap=100):
    if not text or not text.strip():
        return []

    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    # Detect numbered policy sections
    sections = re.split(
        r"(?m)(?=^\s*\d+[.)]\s+[A-Z])",
        text
    )

    sections = [s.strip() for s in sections if s.strip()]

    chunks = []

    for section in sections:

        # Keep complete sections together when possible
        if len(section) <= chunk_size:
            chunks.append(section)
            continue

        # Split large sections at sentence boundaries
        sentences = re.split(
            r"(?<=[.!?])\s+",
            section
        )

        current_chunk = ""

        for sentence in sentences:
            if not sentence.strip():
                continue

            if (
                current_chunk
                and len(current_chunk) + len(sentence) + 1
                > chunk_size
            ):
                chunks.append(current_chunk.strip())

                # Preserve a small overlap
                current_chunk = current_chunk[-overlap:] + " "

            current_chunk += sentence + " "

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

    return chunks


def chunk_pages(pages, chunk_size=700, overlap=100):
    """
    Create policy-based chunks while preserving PDF page numbers.
    """

    all_chunks = []

    for page in pages:
        text = page.get("text", "")
        page_number = page.get("page_number", "Unknown")

        page_chunks = chunk_text(
            text,
            chunk_size,
            overlap
        )

        for chunk in page_chunks:
            all_chunks.append({
                "text": chunk,
                "page_number": page_number
            })

    return all_chunks

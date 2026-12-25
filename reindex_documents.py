
from pathlib import Path
from pypdf import PdfReader

from app.services.chunking import chunk_pages
from app.services.vector_store import store_chunks


# PDF upload directory
upload_dir = Path("app/uploads")


def reindex_all_documents():

    print("\n===== HR POLICY RAG RE-INDEXING =====")

    if not upload_dir.exists():
        print("ERROR: Upload directory does not exist!")
        return

    pdf_files = list(upload_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return

    total_documents = 0
    total_chunks = 0

    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        try:
            reader = PdfReader(pdf_file)

            pages = []

            for page_number, page in enumerate(
                reader.pages, start=1
            ):
                text = page.extract_text() or ""

                if text.strip():
                    pages.append({
                        "page_number": page_number,
                        "text": text
                    })

            if not pages:
                print("WARNING: No readable text found!")
                continue

            # Create policy-based chunks
            chunks = chunk_pages(
                pages,
                chunk_size=700,
                overlap=100
            )

            # Store updated chunks in ChromaDB
            stored = store_chunks(
                chunks,
                pdf_file.name
            )

            total_documents += 1
            total_chunks += stored

            print(f"Pages processed: {len(pages)}")
            print(f"Chunks indexed: {stored}")
            print("Status: SUCCESS")

        except Exception as error:
            print(f"ERROR: {error}")

    print("\n===== RE-INDEXING SUMMARY =====")
    print(f"Documents processed: {total_documents}")
    print(f"Total chunks indexed: {total_chunks}")
    print("Re-indexing process completed!")


if __name__ == "__main__":
    reindex_all_documents()

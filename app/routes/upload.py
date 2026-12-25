from fastapi import APIRouter, UploadFile, File, HTTPException
from pypdf import PdfReader
from pathlib import Path

from app.services.chunking import chunk_pages
from app.services.vector_store import store_chunks, delete_document_chunks

router = APIRouter()

UPLOAD_DIR = Path("app/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_handbook(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="PDF is empty")

    file_path = UPLOAD_DIR / Path(file.filename).name
    file_path.write_bytes(content)

    try:
        reader = PdfReader(file_path)

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            pages.append({
                "page_number": page_number,
                "text": page_text
            })

    except Exception:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Invalid PDF file")

    chunks = chunk_pages(pages)

    stored_chunks = store_chunks(chunks, file_path.name)

    extracted_text = "\n".join(page["text"] for page in pages)

    return {
        "filename": file_path.name,
        "total_pages": len(reader.pages),
        "message": "PDF uploaded and stored successfully",
        "extracted_text_preview": extracted_text[:500],
        "total_chunks": len(chunks),
        "stored_chunks": stored_chunks,
        "chunk_preview": chunks[:2]
    }


@router.get("/documents")
def list_documents():
    pdf_files = sorted(
        [p for p in UPLOAD_DIR.glob("*.pdf") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    return {
        "total_documents": len(pdf_files),
        "documents": [
            {
                "filename": pdf.name,
                "size_bytes": pdf.stat().st_size
            }
            for pdf in pdf_files
        ]
    }


@router.delete("/documents/{filename}")
def delete_document(filename: str):

    if Path(filename).name != filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid PDF filename")

    file_path = UPLOAD_DIR / filename

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Document not found")

    delete_document_chunks(filename)
    file_path.unlink()

    return {
        "filename": filename,
        "message": "Document and its knowledge-base data deleted successfully"
    }

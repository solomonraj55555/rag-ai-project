import PyPDF2

def extract_text_from_pdf(pdf_path):
    """Extract all text from a PDF file."""
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        print(f"Total pages: {len(reader.pages)}")
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
            else:
                print(f"Warning: Page {page_num} has no text")
    return text

def chunk_text(text, chunk_size=500, overlap=100):
    """Split text into overlapping chunks (by words)."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

if __name__ == "__main__":
    pdf_file = "book.pdf"   # <-- make sure your PDF is here
    
    print("Reading PDF...")
    full_text = extract_text_from_pdf(pdf_file)
    
    if not full_text.strip():
        print("Error: No text extracted. Check PDF.")
    else:
        print(f"Extracted {len(full_text)} characters.")
        chunks = chunk_text(full_text, chunk_size=500, overlap=100)
        print(f"Created {len(chunks)} chunks.")
        
        # Save chunks to file
        with open("chunks.txt", "w", encoding="utf-8") as f:
            for i, chunk in enumerate(chunks):
                f.write(f"CHUNK {i}:\n{chunk}\n\n")
        print("Saved chunks.txt")
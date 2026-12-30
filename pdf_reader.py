
from pypdf import PdfReader


def read_pdf(uploaded_file):

    try:
        reader = PdfReader(uploaded_file)

        text = ""

        for page_number, page in enumerate(reader.pages, start=1):

            page_text = page.extract_text()

            if page_text:
                text += f"\n--- Page {page_number} ---\n"
                text += page_text

        if not text.strip():
            return "No readable text found in this PDF."

        return text

    except Exception as e:
        return f"PDF reading error: {e}"

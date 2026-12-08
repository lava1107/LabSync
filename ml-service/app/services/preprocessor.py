import io
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
MAX_IMAGE_DIMENSION = 1800
MAX_PDF_PAGES = 4


def _normalize_pil_image(img: Image.Image) -> bytes:
    """Fix orientation, convert to RGB, bound dimensions, and encode as PNG bytes."""
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max(img.size) > MAX_IMAGE_DIMENSION:
        img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def preprocess_document(
    file_bytes: bytes,
    filename: str = "",
    content_type: str = "",
    max_pages: int = MAX_PDF_PAGES,
) -> list[bytes]:
    """Convert an uploaded PDF or image into normalized PNG page byte payloads."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower() if filename else ""
    is_pdf = content_type == "application/pdf" or ext == ".pdf" or file_bytes[:4] == b"%PDF"

    if is_pdf:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not read PDF file: {exc}") from exc

        if doc.page_count == 0:
            raise ValueError("Uploaded PDF contains no pages.")

        pages: list[bytes] = []
        try:
            page_limit = min(doc.page_count, max_pages)
            matrix = fitz.Matrix(2.0, 2.0)  # ~144-200 DPI for crisp small text
            for idx in range(page_limit):
                pix = doc.load_page(idx).get_pixmap(matrix=matrix, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                pages.append(_normalize_pil_image(img))
        finally:
            doc.close()
        return pages

    if ext and ext not in SUPPORTED_IMAGE_EXTENSIONS and not content_type.startswith("image/"):
        raise ValueError(f"Unsupported file format '{ext or content_type}'. Upload a PDF or image.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            return [_normalize_pil_image(img)]
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image or PDF.") from exc

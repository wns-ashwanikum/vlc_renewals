import asyncio
from typing import List, Union
from pathlib import Path
import fitz  # PyMuPDF
# from PIL import Image
import io

from utils.config import logger

class ImageConverter:
    """Handles document type detection and PDF to image conversion"""
    
    SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    SUPPORTED_PDF_FORMAT = '.pdf'
    
    def is_pdf(self, file_path: str) -> bool:
        """Check if file is PDF"""
        return Path(file_path).suffix.lower() == self.SUPPORTED_PDF_FORMAT
    
    def is_image(self, file_path: str) -> bool:
        """Check if file is supported image format"""
        return Path(file_path).suffix.lower() in self.SUPPORTED_IMAGE_FORMATS
    
    async def _convert_pdf_to_images(self, pdf_file: Path) -> List[bytes]:
        """Convert PDF pages to images"""
        def convert_pdf_sync():
            images = []
            try:
                # doc = fitz.open(pdf_file)
                doc = fitz.open(stream=pdf_file, filetype="pdf")
                for page_num in range(doc.page_count):
                    page = doc[page_num]
                    # Convert page to image with high DPI for better OCR
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))  # 2x scaling
                    img_data = io.BytesIO(pix.pil_tobytes(format="PNG"))
                    images.append(img_data)
                doc.close()
                return images
            except Exception as e:
                raise RuntimeError(f"Error converting PDF to images: {str(e)}")
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, convert_pdf_sync)
    
    async def _process_single_image(self, image_file: bytes) -> List[bytes]:
        """Process single image file"""
        def load_image_sync():
            try:
                return [image_file]
            except Exception as e:
                raise RuntimeError(f"Error reading image file: {str(e)}")
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, load_image_sync)
    
    async def get_images(self, filename: str, file_contents: bytes) -> List[bytes]:
        """
        Process input document and return list of images as bytes
        
        Args:
            filename: filename of PDF or image file
            file_contents: bytes content of the file
            
        Returns:
            List of images as bytes
        """
        filename = Path(filename)
        file_extension = filename.suffix.lower()
        
        if file_extension == self.SUPPORTED_PDF_FORMAT:
            return await self._convert_pdf_to_images(file_contents)
        elif file_extension in self.SUPPORTED_IMAGE_FORMATS:
            return await self._process_single_image(file_contents)
        else:
            raise ValueError(
                f"Unsupported file format: {file_extension}. "
                f"Supported formats: {self.SUPPORTED_IMAGE_FORMATS | {self.SUPPORTED_PDF_FORMAT}}"
            )

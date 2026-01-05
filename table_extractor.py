import asyncio
from typing import Dict, List, Any, Optional
# from azure.ai.documentintelligence.aio import DocumentIntelligenceClient
# from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
from azure.ai.formrecognizer.aio import DocumentAnalysisClient
from azure.core.credentials import AzureKeyCredential
import base64
import os

from utils.config import logger, LOCAL_MODE

class TableExtractor:
    """Extracts tables from images using Azure Document Intelligence"""
    
    def __init__(self, endpoint: str, api_key: str):
        self.endpoint = endpoint
        self.credential = AzureKeyCredential(api_key)
        self.max_concurrent_requests = 10  # Limit concurrent API calls
    
    async def extract_tables_from_image(
        self, 
        page_num: int, 
        image_data: bytes
    ) -> List[Dict]:
        """Extract tables from a single image"""
        try:
            # In LOCAL_MODE, skip Azure Document Intelligence
            if LOCAL_MODE:
                logger.info(f"LOCAL_MODE: Skipping table extraction for page {page_num}")
                return []
            
            async with DocumentAnalysisClient(endpoint=self.endpoint, credential=self.credential) as document_analysis_client:
            # document_analysis_client = DocumentAnalysisClient(endpoint=self.endpoint, credential=self.credential)

                poller = await document_analysis_client.begin_analyze_document(
                    "prebuilt-document",
                    document = image_data
                )

                result = await poller.result()
            
                # Extract table data
                tables = []
                if result.tables:
                    for table_idx, table in enumerate(result.tables):
                        table_data = self._process_table(table, page_num, table_idx)
                        if table_data:
                            tables.append(table_data)
                
                print(f"Page {page_num}: Extracted {len(tables)} tables")
                return tables
        except Exception as e:
            logger.error(f"Error extracting tables from page {page_num}: {str(e)}")
            return []
    
    def _process_table(self, table, page_num: int, table_idx: int) -> Optional[Dict]:
        """Process a single table from Azure Document Intelligence result"""
        try:
            # Initialize table structure
            table_data = {
                'page_number': page_num,
                'table_index': table_idx,
                'row_count': table.row_count,
                'column_count': table.column_count,
                'headers': [],
                'rows': []
            }
            
            # Create matrix to store cell data
            cell_matrix = [['' for _ in range(table.column_count)] for _ in range(table.row_count)]
            
            # Fill matrix with cell data
            for cell in table.cells:
                row_idx = cell.row_index
                col_idx = cell.column_index
                cell_content = cell.content if cell.content else ''
                
                # Handle merged cells by filling all spanned positions
                for r in range(row_idx, row_idx + (cell.row_span or 1)):
                    for c in range(col_idx, col_idx + (cell.column_span or 1)):
                        if r < table.row_count and c < table.column_count:
                            cell_matrix[r][c] = cell_content
            
            # Extract headers (assuming first row contains headers)
            if table.row_count > 0:
                table_data['headers'] = [cell.strip() for cell in cell_matrix[0]]
                
                # Extract data rows (excluding header row)
                for row_idx in range(1, table.row_count):
                    row_data = []

                    for col_idx, header in enumerate(table_data['headers']):
                        if col_idx < len(cell_matrix[row_idx]):
                            row_data.append(cell_matrix[row_idx][col_idx].strip())
                        else:
                            row_data.append('')
                    table_data['rows'].append(row_data)

            return table_data
            
        except Exception as e:
            logger.error(f"Error processing table on page {page_num}, table {table_idx}: {str(e)}")
            return None

    async def extract_tables_many_images(self, images: List[bytes]) -> Dict[int, List[Dict]]:
        """
        Extract tables from multiple images concurrently
        
        Args:
            images: List of image data as bytes
            
        Returns:
            Dictionary with page numbers as keys and extracted tables as values
        """
        # Create semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(self.max_concurrent_requests)
        
        # Create tasks for each image
        tasks = []
        for page_num, image_data in enumerate(images, 1):
            task = self.extract_tables_from_image(semaphore, page_num, image_data)
            tasks.append(task)
        
        # Execute all tasks concurrently
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        page_tables = {}
        for page_num, result in enumerate(results, 1):
            if isinstance(result, Exception):
                logger.info(f"Error processing page {page_num}: {str(result)}")
                page_tables[page_num] = []
            else:
                page_tables[page_num] = result
        
        return page_tables
    
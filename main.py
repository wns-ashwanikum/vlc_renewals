import asyncio
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import json
import base64
#import model.constants as const
#import os
import io
from pydantic import BaseModel, Field
import logging
import os
from pathlib import Path
import time

# Import LiteLLM's `acompletion` lazily with a safe fallback so startup
# doesn't hang if the package tries to initialize heavyweight integrations
# (e.g., GCS/Vertex clients). If unavailable, `acompletion` will be None
# and higher-level code should avoid calling it (LOCAL_MODE will bypass it).
try:
    import litellm
    from litellm import acompletion
    litellm.set_verbose = True
    # Try to enable verbose Litellm debug output to capture provider
    # request/response traces for troubleshooting. Guard this so missing
    # internals won't crash the importer.
    try:
        if hasattr(litellm, '_turn_on_debug'):
            litellm._turn_on_debug()
            logging.getLogger(__name__).info("LiteLLM debug enabled")
        else:
             logging.getLogger(__name__).warning("LiteLLM debug API not available")
    except Exception as _d:
        logging.getLogger(__name__).warning(f"Unable to enable LiteLLM debug: {_d}")
    # Also attach a file handler to capture LiteLLM logger output for post-mortem
    try:
        out_dir = Path(__file__).resolve().parents[1] / 'test_data' / 'output'
        out_dir.mkdir(parents=True, exist_ok=True)
        debug_log = out_dir / 'litellm_debug.log'
        lite_logger = logging.getLogger('LiteLLM')
        fh = logging.FileHandler(debug_log, mode='a', encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(fmt)
        # Avoid adding multiple handlers if already present
        if not any(isinstance(h, logging.FileHandler) and getattr(h, 'baseFilename', None) == str(debug_log) for h in lite_logger.handlers):
            lite_logger.addHandler(fh)
        # also attach to module logger so our debug call messages are captured
        mod_logger = logging.getLogger(__name__)
        if not any(isinstance(h, logging.FileHandler) and getattr(h, 'baseFilename', None) == str(debug_log) for h in mod_logger.handlers):
            mod_logger.addHandler(fh)
    except Exception as _fh_e:
        logging.getLogger(__name__).warning(f"Failed to attach LiteLLM debug file handler: {_fh_e}")
except Exception as _e:
    acompletion = None
    logging.getLogger(__name__).warning(f"LiteLLM import failed: {_e}")

from model.image_converter import ImageConverter
# from model.table_extractor import TableExtractor  # AFR - Commented out, using VLM only
from model.schema_mapper import SchemaMapper
from model.insurer_mapping import insurer_mapping
from utils import config
from utils.config import logger


class PossibleValues(BaseModel):
    field: Optional[str] = Field(None, description="Possible Field Name")
    value: Optional[str] = Field(None, description="Value of the field")
    page_number: Optional[str] = Field(None, description="pageNumber")

class PossibleKVPairs(BaseModel):
    kvpair: List[Optional[PossibleValues]]

# Table extraction models
class TableRow(BaseModel):
    row_index: int = Field(..., description="Row number starting from 0")
    cells: List[str] = Field(..., description="List of cell values in the row")
    is_header: bool = Field(False, description="Whether this row is a header row")

class ExtractedTable(BaseModel):
    table_index: int = Field(..., description="Table number on the page starting from 0")
    headers: List[str] = Field(default=[], description="Column headers if identified")
    rows: List[TableRow] = Field(..., description="All rows in the table")
    total_rows: int = Field(..., description="Total number of rows")
    total_columns: int = Field(..., description="Total number of columns")

class PageTableExtraction(BaseModel):
    page_number: int = Field(..., description="Page number")
    tables: List[ExtractedTable] = Field(default=[], description="All tables found on this page")
    total_tables: int = Field(..., description="Total number of tables on this page")

class DocumentTableExtraction(BaseModel):
    filename: str = Field(..., description="Original filename")
    total_pages: int = Field(..., description="Total number of pages processed")
    page_extractions: List[PageTableExtraction] = Field(..., description="Table extractions for each page")
    total_tables: int = Field(..., description="Total tables across all pages")

# VLM Configuration
VLM_MODEL = "azure/gpt-5.1"
MAX_RETRIES = 3
RETRY_DELAY = 2

# Import the centralized extraction prompt from prompts.py
from model.prompts import direct_table_extraction_prompt



async def direct_image_to_table_extract(image_data: bytes, page_num: int) -> Dict[str, Any]:
    """
    SINGLE-STEP: Direct image to structured table extraction with Pydantic output.
    Passes image directly to VLM with structured response format - no intermediate OCR step.
    Returns dict with tables data.
    """
    # Convert image to base64
    if hasattr(image_data, 'getvalue'):
        image_bytes = image_data.getvalue()
    elif isinstance(image_data, bytes):
        image_bytes = image_data
    else:
        raise ValueError(f"Unsupported image data type: {type(image_data)}")
    
    image_b64 = base64.b64encode(image_bytes).decode('ascii')
    
    # Build the JSON schema for response_format from Pydantic model
    # LiteLLM requires this format for strict JSON schema validation
    try:
        response_format_dict = {
            "type": "json_schema",
            "json_schema": {
                "schema": PageTableExtraction.model_json_schema(),
                "name": "PageTableExtraction",
                "strict": True
            }
        }
    except Exception as schema_e:
        logger.warning(f"Failed to build JSON schema from Pydantic: {schema_e}. Attempting fallback...")
        # Fallback: try to use just the schema without strict mode
        response_format_dict = {
            "type": "json_schema",
            "json_schema": {
                "schema": PageTableExtraction.model_json_schema() if hasattr(PageTableExtraction, 'model_json_schema') else PageTableExtraction.schema(),
                "name": "PageTableExtraction"
            }
        }
    
    # Retry logic
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"Page {page_num}: Direct image-to-table extraction API call (attempt {attempt}/{MAX_RETRIES})...")
            
            resp = await acompletion(
                model=VLM_MODEL,
                max_tokens=8000,
                max_retries=1,
                response_format=response_format_dict,  # Use dict format, not Pydantic model
                messages=[
                    {"role": "user", "content": [
                        {"type": "text", "text": f"{direct_table_extraction_prompt}\n\nExtract all tables from this document image for page {page_num}:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
                    ]}
                ]
            )

            # Debug: persist raw provider response to file for offline analysis
            try:
                out_dir = Path(__file__).parent.parent / "test_data" / "output"
                out_dir.mkdir(parents=True, exist_ok=True)
                raw_file = out_dir / f"provider_raw_doc_{page_num}_{int(time.time())}.txt"
                with open(raw_file, 'w', encoding='utf-8') as rf:
                    try:
                        rf.write(str(resp))
                    except Exception:
                        rf.write(repr(resp))

                # also save first choice content if available
                try:
                    choice_content = resp.choices[0].message.content
                    choice_file = out_dir / f"provider_choice_doc_{page_num}_{int(time.time())}.txt"
                    with open(choice_file, 'w', encoding='utf-8') as cf:
                        if isinstance(choice_content, (str, bytes, bytearray)):
                            cf.write(choice_content if isinstance(choice_content, str) else choice_content.decode('utf-8', errors='ignore'))
                        else:
                            cf.write(repr(choice_content))
                except Exception:
                    pass
            except Exception:
                logger.debug("Failed to write provider debug files")
            
            # Parse response
            content = resp.choices[0].message.content
            if isinstance(content, str):
                try:
                    result_dict = json.loads(content)
                except:
                    result_dict = {"page_number": page_num, "tables": [], "total_tables": 0}
            elif hasattr(content, 'model_dump'):
                result_dict = content.model_dump()
            elif hasattr(content, 'dict'):
                result_dict = content.dict()
            elif isinstance(content, dict):
                result_dict = content
            else:
                result_dict = {"page_number": page_num, "tables": [], "total_tables": 0}
            
            result_dict['page_number'] = page_num
            if 'total_tables' not in result_dict:
                result_dict['total_tables'] = len(result_dict.get('tables', []))
            
            table_count = result_dict['total_tables']
            total_rows = sum(len(t.get('rows', [])) for t in result_dict.get('tables', []))
            logger.info(f"Page {page_num}: Direct extraction SUCCESS - Found {table_count} tables, {total_rows} total rows")
            return result_dict
            
        except Exception as e:
            last_error = str(e)
            logger.warning(f"Page {page_num}: Direct extraction attempt {attempt} failed - {last_error}")
            if attempt < MAX_RETRIES:
                logger.info(f"Page {page_num}: Retrying in {RETRY_DELAY} seconds...")
                await asyncio.sleep(RETRY_DELAY)
    
    logger.error(f"Page {page_num}: Direct extraction FAILED after {MAX_RETRIES} attempts - {last_error}")
    return {"page_number": page_num, "tables": [], "total_tables": 0}


# ============================================================================
# LEGACY EXTRACTION METHODS REMOVED
# Using direct image-to-table extraction only (direct_image_to_table_extract)
# ============================================================================
# async def extract_from_image(
#     table_extractor: TableExtractor, 
#     schema_mapper: SchemaMapper, 
#     user_schema: Dict[str, str], 
#     semaphore: asyncio.Semaphore,
#     image_data: bytes, 
#     page_num: int
# ) -> List[Dict[str, Any]]:
#     """Process a single image to extract and map tables using AFR (Azure Form Recognizer)"""
#     async with semaphore:
#         logger.info(f"Processing page {page_num} using AFR extraction...")
#
#         # Extract tables using TableExtractor (AFR-based)
#         lst_tables, lst_kv = await table_extractor.extract_tables_from_image(page_num, image_data)
#         logger.info(f"Page {page_num}: AFR extracted {len(lst_tables)} tables")
#         
#         await asyncio.sleep(0.5)  # Small delay to avoid overwhelming the API
#         lst_mapped_tables = await schema_mapper.map_tables_to_schema(user_schema, lst_tables, lst_kv, image_data)
#         logger.info(f"Page {page_num}: Mapped {len(lst_mapped_tables)} rows to schema")
#         return lst_mapped_tables


async def extract_from_image_vlm(
    schema_mapper: SchemaMapper, 
    user_schema: Dict[str, str], 
    semaphore: asyncio.Semaphore,
    image_data: bytes, 
    page_num: int
) -> List[Dict[str, Any]]:
    """
    Process a single image to extract and map tables using VLM (Vision Language Model) via LiteLLM.
    Uses DIRECT image-to-table extraction (single API call) instead of two-phase OCR + table extraction.
    """
    async with semaphore:
        logger.info(f"Processing page {page_num} using DIRECT VLM extraction...")
        
        try:
            # SINGLE-STEP: Direct image to structured table extraction
            result_dict = await direct_image_to_table_extract(image_data, page_num)
            
            logger.info(f"Page {page_num}: Direct extraction found {result_dict.get('total_tables', 0)} tables")
            
            # Convert VLM tables to format expected by schema mapper
            tables = result_dict.get('tables', [])
            if not tables:
                logger.warning(f"Page {page_num}: No tables found by direct extraction")
                return []
            
            # Convert VLM table format to schema mapper format
            tables_for_mapping = []
            for table in tables:
                headers = table.get('headers', [])
                rows = []
                for row in table.get('rows', []):
                    if not row.get('is_header', False):
                        rows.append(row.get('cells', []))
                tables_for_mapping.append({'headers': headers, 'rows': rows})
            
            # Map tables to schema
            await asyncio.sleep(0.5)  # Small delay to avoid overwhelming the API
            lst_mapped_tables = await schema_mapper.map_tables_to_schema(
                user_schema, 
                tables_for_mapping, 
                [],  # No key-value pairs from VLM
                image_data
            )
            logger.info(f"Page {page_num}: Mapped {len(lst_mapped_tables)} rows to schema")
            return lst_mapped_tables
            
        except Exception as e:
            logger.error(f"Page {page_num}: VLM extraction failed - {e}")
            return []


def create_df(
    mapped_tables: List[Dict[str, Any]],
    user_schema: Dict[str, str],
    lst_column_names: List[str]
) -> pd.DataFrame:
    """Collate all mapped tables and write to Excel"""
    if not mapped_tables:
        logger.info("No tables found to export")
        return pd.DataFrame(columns=lst_column_names)
    
    # Create DataFrame with proper column order and types
    df = pd.DataFrame(mapped_tables)
    
    # Ensure all schema columns exist
    for col_name in lst_column_names:
        if col_name not in df.columns:
            df[col_name] = None
    
    # Reorder columns according to schema
    df = df[lst_column_names]
    
    # Apply data type conversions
    for col_name, schema in user_schema.items():
        dtype = schema["type"].lower()

        try:
            if dtype in ['date', 'datetime']:
                try:
                    df[col_name] = pd.to_datetime(df[col_name], dayfirst=True, errors='raise').dt.date
                except:
                    logger.info(f"Warning: Could not convert column {col_name} to date, trying alternative formats")
                    df[col_name] = pd.to_datetime(df[col_name], errors='raise').dt.date
                logger.info(f"Column {col_name} converted to datetime")
            elif dtype in ['numeric', 'number', 'float']:
                df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
                logger.info(f"Column {col_name} converted to numeric")
            elif dtype in ['int', 'integer']:
                df[col_name] = pd.to_numeric(df[col_name], errors='coerce').astype('Int64')
                logger.info(f"Column {col_name} converted to integer")
            elif dtype not in ['string', 'text', 'str']:    # at last check if no data-type is matched then convert to string as default
                df[col_name] = df[col_name].astype(str)
            # string is default, no conversion needed
        except Exception as e:
            logger.info(f"Warning: Could not convert column {col_name} to {dtype}: {e}")
    
    return df


def _find_insurer(agent_code, insurer_mapping):
    # Try exact match on key
    insurer = insurer_mapping.get(agent_code, None)
    if insurer:
        return insurer
    agent_code_str = str(agent_code).strip().lower()
    # Try partial/case-insensitive match with both keys and values
    for tp_nummer, insurer_name in insurer_mapping.items():
        tp_nummer_str = str(tp_nummer).strip().lower()
        insurer_name_str = str(insurer_name).strip().lower()
        if tp_nummer_str in agent_code_str or insurer_name_str in agent_code_str:
            return insurer_name
    return None  # No match found


def process_insurer_column(df_final: pd.DataFrame) -> pd.DataFrame:
    """Map Agent_code to Insurer name using the insurer_mapping"""
    if df_final['Agent_code'].nunique() == 1:
        agent_code = df_final['Agent_code'].iloc[0]
        df_final['Insurer'] = _find_insurer(agent_code, insurer_mapping)
    else:
        df_final['Insurer'] = df_final['Agent_code'].apply(lambda code: _find_insurer(code, insurer_mapping))

    return df_final


def process_incasso_type_column(df_final: pd.DataFrame) -> pd.DataFrame:
    """Create a new column Incasso_Type based on comparison of Net_ammount and Comission"""
    if 'Net_ammount' in df_final.columns and 'Comission' in df_final.columns:
        # Compare the values with a small tolerance for floating point precision
        # MI if Net Amount = Commission ; TP if Net Amount ≠ Commission
        tolerance = 1e-6
        df_final['Incasso_Type'] = np.where(
            abs(pd.to_numeric(df_final['Net_ammount'], errors='coerce') - pd.to_numeric(df_final['Comission'], errors='coerce')) < tolerance,
            'MI', 'TP'
        )
    else:
        df_final['Incasso_Type'] = None
    
    return df_final


def process_term_column(df: pd.DataFrame) -> pd.DataFrame:
    """Remove currency symbols, codes, and clean the Term column"""
    if 'Term' in df.columns:
        import re
        
        # List of common currency symbols to remove
        currency_symbols = [
            '€', '$', '£', '¥', '₹', '₽', '₩', '₦', '₫', '₪', '฿', '₴', '₱', '₲', '₵',
        ]
        
        # Currency codes and names to remove (case insensitive handled separately)
        currency_codes = [
            'EUR', 'USD', 'GBP', 'JPY', 'INR', 'RUB', 'KRW', 'NGN', 'VND', 'ILS', 'THB',
            'CHF', 'CAD', 'AUD', 'NZD', 'SEK', 'NOK', 'DKK', 'PLN', 'CZK', 'HUF',
            'EURO', 'DOLLAR', 'POUND', 'YEN',
        ]
        
        def clean_term(value):
            if pd.isna(value) or value is None:
                return value
            
            value_str = str(value).strip()
            original_value = value_str
            
            # Remove currency symbols
            for symbol in currency_symbols:
                value_str = value_str.replace(symbol, '')
            
            # Remove currency codes (case insensitive, with word boundaries)
            for code in currency_codes:
                # Pattern to match currency code as standalone word (case insensitive)
                pattern = r'\b' + re.escape(code) + r'\b'
                value_str = re.sub(pattern, '', value_str, flags=re.IGNORECASE)
            
            # Also handle patterns like "1 EUR" or "EUR 1" 
            value_str = re.sub(r'\b(euro|eur|dollar|usd|pound|gbp|yen|jpy)\b', '', value_str, flags=re.IGNORECASE)
            
            # Clean up extra whitespace and multiple spaces
            value_str = ' '.join(value_str.split())
            value_str = value_str.strip()
            
            # Log if something was removed
            if value_str != original_value.strip():
                logger.debug(f"Term cleaned: '{original_value}' -> '{value_str}'")
            
            return value_str if value_str else None
        
        df['Term'] = df['Term'].apply(clean_term)
        logger.info("Applied process_term_column - removed currency symbols and codes from Term field")
    
    return df


def process_policy_number_column(df: pd.DataFrame) -> pd.DataFrame:
    """Copy Package_number to Policy_number when Policy_number is empty/null"""
    if 'Policy_number' in df.columns and 'Package_number' in df.columns:
        # Count how many Policy_number values are empty before filling
        empty_before = df['Policy_number'].isna().sum() + (df['Policy_number'] == '').sum() + (df['Policy_number'] == 'None').sum()
        
        # Fill Policy_number with Package_number where Policy_number is empty/null
        def fill_policy_number(row):
            policy = row['Policy_number']
            package = row['Package_number']
            
            # Check if Policy_number is empty/null
            if pd.isna(policy) or policy is None or str(policy).strip() == '' or str(policy).strip().lower() == 'none':
                # Use Package_number if available
                if not pd.isna(package) and package is not None and str(package).strip() != '' and str(package).strip().lower() != 'none':
                    return package
            return policy
        
        df['Policy_number'] = df.apply(fill_policy_number, axis=1)
        
        # Count how many were filled
        empty_after = df['Policy_number'].isna().sum() + (df['Policy_number'] == '').sum() + (df['Policy_number'] == 'None').sum()
        filled_count = empty_before - empty_after
        
        logger.info(f"Applied process_policy_number_column - copied Package_number to Policy_number for {filled_count} rows")
    
    return df


def fill_with_common_value(df, threshold=0.5):
    """
    Fill missing values in each column with the most common value if it's dominant.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataframe to process
    threshold : float, default=0.5
        The minimum proportion (0-1) of non-null values that should be the same
        for filling to occur.
    
    Returns:
    --------
    pandas.DataFrame
        A new dataframe with missing values filled
    """
    df_filled = df.copy()
    
    for col in df_filled.columns:
        # Get non-null values
        non_null_values = df_filled[col].dropna()
        
        # Skip if column is entirely empty
        if len(non_null_values) == 0:
            continue
        
        # Skip if no missing values
        if df_filled[col].isna().sum() == 0:
            continue
        
        # Get value counts
        value_counts = non_null_values.value_counts()
        
        # Get the most common value and its frequency
        most_common_value = value_counts.index[0]
        most_common_count = value_counts.iloc[0]
        
        # Calculate the proportion of the most common value
        proportion = most_common_count / len(non_null_values)
        
        # If the most common value appears in >= threshold of non-null values, fill NaNs
        if proportion >= threshold:
            df_filled[col] = df_filled[col].fillna(most_common_value)
            logger.info(f"Column '{col}': Filled missing values with '{most_common_value}' ({proportion:.1%})")
    
    return df_filled


async def extract(
    doc_id: str, 
    filename: str, 
    file_contents: bytes, 
    user_schema: dict
) -> Dict[str, Any]:
    """
    Extract tables from the document and return structured data using VLM.
    
    Args:
        doc_id: Unique identifier for the document
        filename: Name of the document file
        file_contents: Binary content of the document
        user_schema: User-defined schema for table mapping
    
    Returns:
        Dictionary with extraction results
    """
    try:
        logger.info(f"Starting table extraction for: {filename}")
        logger.info(f"Extraction method: VLM (Vision Language Model)")

        try:
            # Step 1: Process document and get images
            image_converter = ImageConverter()
            images = await image_converter.get_images(filename, file_contents)
            logger.info(f"Converted document into {len(images)} images")
        except Exception as e:
            logger.error(f"Error converting document to images: {str(e)}")
            raise Exception(f"Failed to process document {filename}: {str(e)}")
        
        try:
            # Step 2: Extract tables using VLM
            schema_mapper = SchemaMapper(config.az_openai_api_base, config.az_openai_api_key, config.llm_deployment_name)
            
            # Create semaphore to limit concurrent requests
            semaphore = asyncio.Semaphore(config.max_concurrent_requests)

            logger.info("Using VLM extraction method...")
            tasks = []
            for page_num, image_data in enumerate(images, 1):
                task = extract_from_image_vlm(schema_mapper, user_schema, semaphore, image_data, page_num)
                tasks.append(task)

            mapped_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Filter out exceptions and flatten results
            mapped_tables = []
            for result in mapped_results:
                if not isinstance(result, Exception) and result:
                    if isinstance(result, list):
                        mapped_tables.extend(result)
                    else:
                        mapped_tables.append(result)
            
            logger.info(f"Total mapped rows: {len(mapped_tables)}")
            
        except Exception as e:
            logger.error(f"Error extracting tables: {str(e)}")
            raise Exception(f"Failed to process document {filename}: {str(e)}")
        
        try:
            lst_column_names = ["Agent_code", "Insurer_name", "Year_and_month", "Expiration_date", "Policy_number", "Package_number", "Claim_number", "Internal_Claim_number", "Insurer", "Branch_code", "License_plate", "Transaction_Type", "Incasso_Type", "Description", "Term", "Gross_Premium", "Insurance_tax", "Costs", "Prolongatie_Premie", "Comission", "Net_ammount", "Insured_amount", "Ipt", "Ipt_payable_by", "Collected_by"]
            # Step 3: Post-processing & create final DataFrame
            df_final = create_df(mapped_tables, user_schema, lst_column_names)
            logger.info(f"Created final DataFrame with {len(df_final)} rows and {len(df_final.columns)} columns")

            # Final refinements
            df_final = process_incasso_type_column(df_final)       # Post-process "Incasso_Type" column
            logger.info(f"Applied process_incasso_type_column")
            df_final = process_insurer_column(df_final)            # Post-process "Insurer" column
            logger.info(f"Applied process_insurer_column")
            df_final = process_term_column(df_final)               # Post-process "Term" column - remove currency
            logger.info(f"Applied process_term_column")
            df_final = process_policy_number_column(df_final)      # Copy Package_number to Policy_number if empty
            logger.info(f"Applied process_policy_number_column")
            df_final = fill_with_common_value(df_final, threshold=0.5)  # Fill missing values with common values
            logger.info(f"Applied fill_with_common_value")
            logger.info(f"Final DataFrame: {len(df_final)} rows, {len(df_final.columns)} columns")
        except Exception as e:
            logger.error(f"Error in post-processing: {str(e)}")
            raise Exception(f"Failed to process document {filename}: {str(e)}")

        logger.info(f"Tables extraction completed for {filename} using VLM method")

        return {
            "docId": doc_id, 
            "filename": filename, 
            "status": "completed", 
            "msg": "Extraction completed using VLM method", 
            "extraction_method": "VLM",
            "extracted_details": df_final
        }, 200
    except Exception as e:
        logger.error(f"Exception: {str(e)}")
        return {
            "docId": doc_id,
            "filename": filename,
            "status": "failed",
            "msg": str(e),
            "extraction_method": "VLM",
            "extracted_details": None
        }, 500


if __name__ == "__main__":
    filename_schema = r'C:\Users\u515865\OneDrive - WNS\Documents\VLC_Renewals\cp-howden-skense-backend\ml\api\vlc_renewal_contextualization\app\model\vlc_schema.json'
    filename_doc = r'C:\Users\u515865\OneDrive - WNS\Documents\VLC_Renewals\cp-howden-skense-backend\ml\api\vlc_renewal_contextualization\app\test_data\input\ASR schade borderel nov.pdf'
    
     # Example usage
    with open(filename_schema, 'r') as f:
         user_schema = json.load(f)

    with open(filename_doc, 'rb') as f:
         file_contents = f.read()
    
    op = asyncio.run(extract(
         doc_id="12345",
         filename=filename_doc,
         file_contents=file_contents,
         user_schema=user_schema
     ))

    fname = filename_doc.split('\\')[-1].replace('.pdf', '.xlsx').replace('.PDF', '.xlsx')

    df = op[0]['extracted_details']
    df.to_excel(rf"C:\Users\u515865\OneDrive - WNS\Documents\VLC_Renewals\cp-howden-skense-backend\ml\api\vlc_renewal_contextualization\app\test_data\output\output_{fname}", index=False)
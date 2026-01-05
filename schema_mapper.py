"""
schema_mapper.py
Maps tables extracted by Azure Document Intelligence to a user-defined schema
using LiteLLM and Instructor for structured output.
"""

import base64
import json
from typing import Any, Dict, List, Optional
from ast import literal_eval
import instructor
from litellm import completion, acompletion
from pydantic import create_model, BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential, wait_random_exponential

from model.prompts import system_prompt, user_prompt
from utils.config import logger


class SchemaMapper:
    """Maps extracted table data to user-defined schema using GPT-4o via LiteLLM"""
    
    def __init__(self, azure_openai_base_url, azure_openai_key, deployment_name: str = "azure/gpt-4o"):
        # self.client = instructor.from_litellm(completion)  # synchronous
        self.async_client = instructor.from_litellm(acompletion)  # asynchronous
        self.tokens_prompt = 0
        self.tokens_completion = 0
        self.model = deployment_name
        self.default_model = deployment_name
        self.azure_openai_base_url = azure_openai_base_url
        self.azure_openai_key = azure_openai_key
        self.azure_openai_api_version = "2025-01-01-preview"  # Adjust as needed

    # Updated retry decorator with longer wait times
    @retry(
        stop=stop_after_attempt(3),  # Increased from 3 to 5 attempts
        wait=wait_exponential(multiplier=2, min=10, max=120)  # Increased wait times: min=10s, max=120s, multiplier=2
    )
    async def _call_llm_with_retry(
        self, 
        model: str, 
        system_prompt: str, 
        user_prompt: str, 
        image_encoded_data: bytes,
        response_model: BaseModel
    ):
        """Call LLM with retry logic and structured output"""

        try:
            resp, completion_data = await self.async_client.chat.completions.create_with_completion(
                base_url = self.azure_openai_base_url,
                api_version = self.azure_openai_api_version,
                api_key = self.azure_openai_key,
                model=model,
                messages=[
                    {
                        "role": "system", 
                        "content": system_prompt
                    },
                    {
                        "role": "user", 
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_encoded_data}"}}
                        ]
                    }
                ],
                response_model=response_model,
                temperature=0.1,
                max_tokens=16000,
                timeout=180  # Added 3-minute timeout for individual requests
            )
            
            logger.info(f"LLM response received: {resp}")
            if not resp:
                raise ValueError("Empty response received from LLM")
            
            completion_dict = completion_data.model_dump()
            logger.info(f"LLM completion data: {completion_dict}")
            
            self.tokens_prompt += completion_dict['usage']['prompt_tokens']
            self.tokens_completion += completion_dict['usage']['completion_tokens']
            self.model = completion_dict['model']
            
            # Convert to dict for processing
            resp_dict = resp.dict() if hasattr(resp, 'dict') else resp.model_dump()
            
            # # Validate that we have meaningful data
            # if isinstance(resp_dict, dict):
            #     non_empty_keys = sum(1 for value in resp_dict.values() if value not in [None, "", [], {}])
            #     if non_empty_keys < 1:
            #         raise ValueError(f"Only {non_empty_keys} keys have non-empty values. At least 1 required.")
            
            return resp_dict
        except Exception as e:
            logger.error(f"Error calling LLM (attempt will retry if retries remaining): {str(e)}")
            raise  # Re-raise to trigger retry

    def _create_dynamic_list_model(self, user_schema: Dict[str, str]) -> type[BaseModel]:
        """Create a model that represents a list of table rows"""
        
        # Type mapping for different data types
        type_mapping = {
            "text": (Optional[str], None),
            "string": (Optional[str], None),
            "str": (Optional[str], None),
            "numeric": (Optional[float], None),
            "number": (Optional[float], None),
            "float": (Optional[float], None),
            "int": (Optional[int], None),
            "integer": (Optional[int], None),
            "datetime": (Optional[str], None),  # Keep as string, convert later
            "date": (Optional[str], None),
            "bool": (Optional[bool], None),
            "boolean": (Optional[bool], None),
        }

        # Build fields dictionary
        fields = {}
        for col_name, schema in user_schema.items():
            field_type, default = type_mapping.get(schema["type"].lower(), (Optional[str], None))
            fields[col_name] = (field_type, default)
        
        RowModel = create_model('TableRowModel', **fields)
        
        class TableDataModel(BaseModel):
            rows: List[RowModel] = []
        
        return TableDataModel

    async def map_tables_to_schema(
        self, 
        user_schema: Dict[str, str], 
        tables: List[Dict], 
        page_image: bytes
    ) -> List[Dict[str, Any]]:
        """
        Map extracted tables to user-defined schema
        
        Args:
            user_schema: Dictionary with column names and data types
            tables: List of extracted tables from Azure Document Intelligence
            page_image: Original page image for visual context (base64 encoded in prompt)
            
        Returns:
            List of dictionaries matching user schema
        """
        if not tables:
            return []
        
        try:
            # Convert image to base64 for reference (mention in prompt)
            # image_b64 = base64.b64encode(page_image).decode('utf-8')
            image_data = base64.b64encode(page_image.getvalue()).decode("ascii")

            rows = []
            for table in tables:
                # Create system and user prompts
                system_prompt = self._create_system_prompt(user_schema)
                user_prompt = self._create_user_prompt(user_schema, table)
                
                # Create dynamic response model
                response_model = self._create_dynamic_list_model(user_schema)
                
                # Call LLM with structured output
                result = await self._call_llm_with_retry(
                    self.default_model, 
                    system_prompt, 
                    user_prompt, 
                    image_data,
                    response_model
                )
                print(f"{result=}")

                # Extract rows from the structured response
                if isinstance(result, dict) and 'rows' in result:
                    table_rows = result['rows']
                elif isinstance(result, list):
                    table_rows = result
                else:
                    table_rows = [result] if result else []
                
                rows.extend(table_rows)
            
            # Convert to list of dictionaries
            mapped_tables = []
            for row in rows:
                if hasattr(row, 'dict'):
                    mapped_tables.append(row.dict())
                elif hasattr(row, 'model_dump'):
                    mapped_tables.append(row.model_dump())
                elif isinstance(row, dict):
                    mapped_tables.append(row)
            
            return mapped_tables
            
        except Exception as e:
            logger.error(f"Error mapping tables to schema: {str(e)}")
            return []

    def _create_system_prompt(self, user_schema: Dict[str, str]) -> str:
        """Create system prompt for LLM"""
        schema_description = "\n".join([
            f"- {col_name}: {schema}" for col_name, schema in user_schema.items()
        ])
        
        return system_prompt + f"\n\nUSER-DEFINED SCHEMA:\n{schema_description}"

    def _create_user_prompt(
        self, 
        user_schema: Dict[str, str], 
        tables: List[Dict]
    ) -> str:
        """Create user prompt with table data and image context"""
        
        tables_json = json.dumps(tables, indent=2)
        schema_json = json.dumps(user_schema, indent=2)
        
        return f"{user_prompt}\n\nUSER SCHEMA:\n{schema_json}\n\nEXTRACTED TABLE DATA:\n{tables_json}"

    async def get_usage_stats(self) -> Dict[str, Any]:
        """Get token usage statistics"""
        return {
            "prompt_tokens": self.tokens_prompt,
            "completion_tokens": self.tokens_completion,
            "total_tokens": self.tokens_prompt + self.tokens_completion,
            "model": self.model
        }

    def reset_usage_stats(self):
        """Reset token usage counters"""
        self.tokens_prompt = 0
        self.tokens_completion = 0


# Alternative implementation with both pydantic and prompt-based methods
class SchemaMapperAdvanced(SchemaMapper):
    """Extended version with multiple extraction methods"""
    
    # Updated retry for advanced methods as well
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=10, max=120)
    )
    async def _call_llm_with_retry_advanced(
        self, 
        model: str, 
        system_prompt: str, 
        user_prompt: str, 
        response_model: BaseModel
    ):
        """Call LLM with retry logic for advanced methods"""
        try:
            resp, completion_data = await self.async_client.chat.completions.create_with_completion(
                base_url=self.azure_openai_base_url,
                api_version=self.azure_openai_api_version,
                api_key=self.azure_openai_key,
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_model=response_model,
                temperature=0.1,
                max_tokens=4000,
                timeout=180
            )
            
            if not resp:
                raise ValueError("Empty response received from LLM")
            
            completion_dict = completion_data.model_dump()
            
            self.tokens_prompt += completion_dict['usage']['prompt_tokens']
            self.tokens_completion += completion_dict['usage']['completion_tokens']
            self.model = completion_dict['model']
            
            return resp.dict() if hasattr(resp, 'dict') else resp.model_dump()
            
        except Exception as e:
            logger.error(f"Error calling LLM advanced (attempt will retry if retries remaining): {str(e)}")
            raise
    
    async def pydantic_extract(
        self, 
        user_schema: Dict[str, str], 
        tables: List[Dict], 
        page_image: bytes, 
        model: str = None
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Extract using Pydantic structured extraction"""
        
        model = model or self.default_model
        system_prompt = self._create_system_prompt(user_schema)
        user_prompt = self._create_user_prompt(user_schema, tables)
        response_model = self._create_dynamic_list_model(user_schema)
        
        final_query = f"Map the table data to the user schema from the following context:\n{user_prompt}"
        
        try:
            result = await self._call_llm_with_retry_advanced(model, system_prompt, final_query, response_model)
            
            # Process result
            if isinstance(result, dict) and 'rows' in result:
                mapped_rows = [row.dict() if hasattr(row, 'dict') else row for row in result['rows']]
            else:
                mapped_rows = [result] if result else []
            
            usage = await self.get_usage_stats()
            return mapped_rows, usage
            
        except Exception as e:
            logger.error(f"Pydantic extraction failed: {e}")
            return [], await self.get_usage_stats()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=10, max=120)
    )
    async def prompt_extract(
        self, 
        user_schema: Dict[str, str], 
        tables: List[Dict], 
        page_image: bytes, 
        model: str = None
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Extract using prompt-based method with JSON parsing"""
        
        model = model or self.default_model
        system_prompt = self._create_system_prompt(user_schema)
        user_prompt = self._create_user_prompt(user_schema, tables)
        
        final_query = f"Map the table data to the user schema and return as JSON array:\n{user_prompt}"
        
        try:
            resp = await acompletion(
                base_url=self.azure_openai_base_url,
                api_version=self.azure_openai_api_version,
                api_key=self.azure_openai_key,
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": final_query}
                ],
                temperature=0.1,
                timeout=180  # Added timeout here too
            )
            
            content = resp.choices[0].message.content
            completion_dict = resp.model_dump()
            
            # Update usage stats
            self.tokens_prompt += completion_dict['usage']['prompt_tokens']
            self.tokens_completion += completion_dict['usage']['completion_tokens']
            self.model = completion_dict['model']
            
            # Parse JSON from response
            json_start = content.find('[')
            json_end = content.rfind(']')
            
            if json_start != -1 and json_end != -1:
                json_str = content[json_start:json_end + 1]
                json_str = json_str.strip().replace(';', '')
                result = literal_eval(json_str) if json_str.startswith('[') else json.loads(json_str)
                mapped_rows = result if isinstance(result, list) else [result]
            else:
                mapped_rows = []
            
            usage = await self.get_usage_stats()
            return mapped_rows, usage
            
        except Exception as e:
            logger.error(f"Prompt extraction failed: {e}")
            raise  # Re-raise to trigger retry

    async def extract_with_method(
        self, 
        user_schema: Dict[str, str], 
        tables: List[Dict], 
        page_image: bytes, 
        method: str = "pydantic", 
        model: str = None
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Extract using specified method (pydantic or prompt)"""
        
        if method == "pydantic":
            return await self.pydantic_extract(user_schema, tables, page_image, model)
        else:
            return await self.prompt_extract(user_schema, tables, page_image, model)
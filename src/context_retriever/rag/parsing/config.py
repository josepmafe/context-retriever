from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from .._shared.config import CommonConfig


class ParsingConfig(CommonConfig):
    """Configuration for parsing, i.e., extracting and processing the content from a given file."""

    model_config = SettingsConfigDict(env_prefix="rag__parsing__", env_file=".env", extra="ignore", frozen=True)

    parser_type: Literal["deterministic", "llm"] = Field(
        default="deterministic",
        description="The type of parser to use. Can be 'deterministic' or 'llm'.",
    )

    # for deterministic parser
    include_images: bool = Field(
        default=False,
        description="Whether to include images content in the parsing step.",
    )
    include_headers: bool = Field(
        default=True,
        description="Whether to include headers content in the parsing step.",
    )
    include_footers: bool = Field(
        default=False,
        description="Whether to include footers content in the parsing step.",
    )

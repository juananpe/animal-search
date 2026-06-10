"""Esquemas Pydantic de la API."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Consulta textual")
    top_k: int = Field(5, ge=1, le=50, description="Número de resultados")


class SearchResult(BaseModel):
    image_url: str
    animal: str
    score: float
    filename: str
    relative_path: str


class SearchResponse(BaseModel):
    results: list[SearchResult]


class HealthResponse(BaseModel):
    status: str = "ok"
    indexed_images: int = 0

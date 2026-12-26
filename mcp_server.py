"""MCP server: lets an MCP client search the material and manage study plans.

Run: python mcp_server.py   (communicates over stdio)
"""
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from app.factory import Services, build_services
from app.schemas import StudyPlan


def create_server(services: Services | None = None) -> MCPServer:
    server = MCPServer("studydesk")
    cache: list[Services] = [services] if services else []

    def get() -> Services:
        if not cache:
            from app.config import Settings

            cache.append(build_services(Settings()))
        return cache[0]

    @server.tool()
    def search_material(query: str, top_k: int = 4) -> list[dict]:
        """Search the study material and return matching passages."""
        if not 3 <= len(query) <= 500 or not 1 <= top_k <= 10:
            raise ValueError("query needs 3-500 characters and top_k 1-10")
        return [hit.model_dump() for hit in get().rag.retrieve(query, top_k)]

    @server.tool()
    def save_study_plan(plan: StudyPlan) -> str:
        """Save a study plan."""
        get().plans.save(plan)
        return "Saved."

    @server.tool()
    def list_study_plans() -> list[dict]:
        """List saved study plans."""
        return [plan.model_dump() for plan in get().plans.list()]

    return server


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)  # so .env and storage/ are found
    create_server().run()

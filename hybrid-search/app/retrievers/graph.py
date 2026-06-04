import re
from neo4j import AsyncGraphDatabase
from app.config import settings

class GraphRetriever:
    def __init__(self):
        self.driver = None

    async def connect(self):
        self.driver = AsyncGraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
        )

    async def close(self):
        if self.driver:
            await self.driver.close()

    async def search(self, query: str, top_k: int):
        words = query.lower().split()
        if not words:
            return []
        # Escape regex special characters
        pattern = "|".join(re.escape(w) for w in words)
        cypher = """
        MATCH (d:Document)
        WHERE d.text =~ $regex OR d.title =~ $regex
        RETURN d.id AS id, d.title AS title, d.text AS text, 1.0 AS score
        LIMIT $top_k
        """
        async with self.driver.session() as session:
            result = await session.run(cypher, regex=f"(?i).*({pattern}).*", top_k=top_k)
            records = await result.data()
        return records

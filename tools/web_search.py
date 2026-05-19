def invoke(query: str, num_results: int = 5) -> str:
    """Stub web search — replace with a real search API integration."""
    results = [
        f"Result {i+1} for '{query}': [stub content — integrate a real search API]"
        for i in range(num_results)
    ]
    return "\n".join(results)

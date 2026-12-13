# Deploying a FastAPI Service with Docker

FastAPI runs on an ASGI server such as Uvicorn and generates interactive API documentation automatically from type hints. Pydantic models validate every request body, so malformed input is rejected with a clear error before it reaches application code.

Packaging the service in a Docker container makes the runtime reproducible. Platforms such as Render build the image, inject a PORT environment variable and route traffic to the container, so the server must bind to 0.0.0.0 and read that port.

A health endpoint, commonly /health, lets the platform probe the container and restart it when it stops responding. Heavy resources such as indexes should be loaded once at startup instead of on every request.

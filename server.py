"""Entry point for uv run server"""
import uvicorn

def main():
    uvicorn.run("app:app", host="0.0.0.0", port=7860, workers=1)


if __name__ == "__main__":
    main()

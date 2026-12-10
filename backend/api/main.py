from fastapi import FastAPI

app = FastAPI(title='HR AI Agent')


@app.get('/health')
def health() -> dict:
    return {'status': 'ok'}
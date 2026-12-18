FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Builds from the full dataset if data/tmdb_5000_*.csv is present, otherwise from the bundled sample.
RUN if [ -f data/tmdb_5000_movies.csv ]; then python scripts/build_index.py; \
    else python scripts/build_index.py --data data/sample; fi
EXPOSE 8000
CMD ["uvicorn", "cinematch.api:app", "--host", "0.0.0.0", "--port", "8000"]

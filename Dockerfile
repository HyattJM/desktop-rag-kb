# Use a lightweight Python base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (to cache the layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code, including chroma_db
COPY . .

# Expose the port (Railway uses the $PORT env variable, default to 8501 for local testing)
ENV PORT=8501
EXPOSE $PORT

# Start Streamlit using the dynamic PORT variable
CMD sh -c "streamlit run app.py --server.port $PORT --server.address 0.0.0.0"

# Python version matches the environment that created model.joblib.
FROM python:3.13-slim

# Project directory inside the image.
WORKDIR /app

# Install the pinned Python packages.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the trained model and the Streamlit app.
# predict.py looks for model.joblib one level above app/ -> /app/model.joblib
COPY model.joblib .
COPY app/ ./app/

# Streamlit listens on this port inside the container.
EXPOSE 8501

# Start the app; 0.0.0.0 makes it reachable from outside the container.
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

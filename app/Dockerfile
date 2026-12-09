FROM python:3.12-slim
WORKDIR /app
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/app.py .
COPY app/templates/ templates/
COPY model/model.joblib model/model.joblib
ENV MODEL_PATH=/app/model/model.joblib
EXPOSE 5000
CMD ["gunicorn", "-b", "0.0.0.0:5000", "app:app"]
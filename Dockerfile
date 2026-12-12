FROM python:3.11-slim
WORKDIR /app
ENV AWS_EC2_METADATA_DISABLED=true \
    AWS_REQUEST_CHECKSUM_CALCULATION=when_required \
    AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . ./
RUN dvc config --local core.no_scm true
CMD ["sh", "-c", "dvc pull && dvc repro"]

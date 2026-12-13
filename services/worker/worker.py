# -----------------------------------------------------------
# ScoutAI Worker
# -----------------------------------------------------------
# This script runs continuously in the background.
# It listens to the SQS job queue, retrieves one job at a time,
# calls the analysis pipeline, uploads the results to S3,
# and updates DynamoDB to mark the job as completed.
# -----------------------------------------------------------

import os
import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from pipeline import run_pipeline

# ----------------------------
# Environment configuration
# ----------------------------
REGION     = os.getenv("AWS_REGION", "eu-central-1")
QUEUE_URL  = os.environ["SQS_JOBS_URL"]   # SQS queue that holds job messages
BUCKET     = os.environ["S3_BUCKET"]      # S3 bucket for inputs/outputs
JOBS_TABLE = os.environ["JOBS_TABLE"]     # DynamoDB table tracking job statuses
VISIBILITY = 300  # seconds a received job is hidden from other receives; matches infra/main.tf
HEARTBEAT  = 60   # seconds between renewals of that, while a job runs

# ----------------------------
# Initialize AWS service clients
# ----------------------------
sqs = boto3.client("sqs", region_name=REGION)
s3  = boto3.client("s3", region_name=REGION)
ddb = boto3.resource("dynamodb", region_name=REGION).Table(JOBS_TABLE)

# ----------------------------
# Utility: current UTC timestamp in ISO 8601 format
# ----------------------------
def now_iso():
    return datetime.now(timezone.utc).isoformat()

# ----------------------------
# Update job status in DynamoDB
# ----------------------------
def update_status(job_id, status, extra=None):
    expr = "SET #s=:s, updatedAt=:u"
    names = {"#s": "status"}  # status is reserved keyword, so we alias it
    vals  = {":s": status, ":u": now_iso()}

    if extra:
        for k, v in extra.items():
            expr += f", #{k} = :{k}"
            names[f"#{k}"] = k  # aliased too: error is also reserved
            vals[f":{k}"] = v

    ddb.update_item(
        Key={"jobId": job_id},
        UpdateExpression=expr,
        ExpressionAttributeNames=names,
        ExpressionAttributeValues=vals,
    )

# ----------------------------
# Process one job from the queue
# ----------------------------
def process(job: dict):
    job_id    = job["jobId"]
    s3_key_in = job.get("s3KeyInput", "uploads/sample.mp4")

    # 0️⃣ Don't run a finished job again if it's delivered again: its delete
    # was lost, or it ran past SQS's 12 h visibility limit
    if ddb.get_item(Key={"jobId": job_id}).get("Item", {}).get("status") == "COMPLETED":
        print("Job already completed, skipping:", job_id)
        return

    # 1️⃣ Mark job as "PROCESSING" in DynamoDB
    try:
        update_status(job_id, "PROCESSING")
    except ClientError as e:
        print("WARN: could not mark PROCESSING:", e)

    def progress(pct):
        # Detection runs locally, so a network drop mustn't fail hours of it
        try:
            update_status(job_id, "PROCESSING", extra={"progress": pct})
        except (BotoCoreError, ClientError) as e:
            print("WARN: could not save progress:", e)

    # 2️⃣ Run the analysis pipeline
    try:
        metrics, output_bytes = run_pipeline(job_id, s3, BUCKET, s3_key_in, progress)
    except Exception as e:
        print("ERROR in pipeline:", e)
        update_status(job_id, "FAILED", extra={"error": str(e)})
        return

    # 3️⃣ Define S3 output keys
    metrics_key = f"metrics/{job_id}.json"  # metrics JSON file
    output_key  = f"outputs/{job_id}.txt"   # placeholder for annotated video

    # 4️⃣ Upload the results to S3
    try:
        s3.put_object(
            Bucket=BUCKET,
            Key=metrics_key,
            Body=json.dumps(metrics).encode("utf-8"),
            ContentType="application/json",
        )
        s3.put_object(
            Bucket=BUCKET,
            Key=output_key,
            Body=output_bytes,
            ContentType="text/plain",
        )
    except ClientError as e:
        print("ERROR uploading results to S3:", e)
        update_status(job_id, "FAILED", extra={"error": f"S3 upload failed: {e}"})
        return

    # 5️⃣ Mark job as COMPLETED and store output paths in DynamoDB
    update_status(
        job_id,
        "COMPLETED",
        extra={"metricsKey": metrics_key, "s3KeyOutput": output_key, "progress": 100},
    )

# ----------------------------
# Main event loop
# ----------------------------
def next_message():
    """The next job message, or None if none came within the long poll."""
    resp = sqs.receive_message(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=1,
        WaitTimeSeconds=20,   # long polling
        VisibilityTimeout=VISIBILITY,
        MessageSystemAttributeNames=["ApproximateReceiveCount"],
    )
    return resp["Messages"][0] if "Messages" in resp else None


@contextmanager
def hidden(receipt):
    """Keep a received message hidden from other receives while the block
    runs, by renewing its visibility timeout every HEARTBEAT seconds: a full
    match runs for hours, far past VISIBILITY. A failed renewal is logged and
    the next one still tried, so a network drop shorter than VISIBILITY
    changes nothing."""
    stop = threading.Event()

    def renew():
        while not stop.wait(HEARTBEAT):
            try:
                sqs.change_message_visibility(
                    QueueUrl=QUEUE_URL, ReceiptHandle=receipt, VisibilityTimeout=VISIBILITY
                )
            except (BotoCoreError, ClientError) as e:
                print("WARN: could not renew the job's visibility:", e)

    thread = threading.Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def handle(msg):
    """Process one job message and delete it from the queue when done."""
    try:
        job = json.loads(msg["Body"])
        print(f"Job {job['jobId']}, delivery {msg['Attributes']['ApproximateReceiveCount']}")
        with hidden(msg["ReceiptHandle"]):
            process(job)
        sqs.delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=msg["ReceiptHandle"])
    except Exception as e:
        print("ERROR processing job:", e)
        # msg not deleted -> SQS will retry or send to DLQ


def main():
    print("Worker started. Listening to queue:", QUEUE_URL)

    while True:
        msg = next_message()
        if msg is None:
            continue
        handle(msg)
        time.sleep(1)  # avoid tight loop

# ----------------------------
# Entry point
# ----------------------------
if __name__ == "__main__":
    main()

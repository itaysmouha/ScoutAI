import json
import os
import time

import boto3
import pytest
from botocore.exceptions import EndpointConnectionError
from moto import mock_aws

# worker.py reads its config at import time, so set it before the fixture
# imports it. Fake credentials keep tests off real AWS.
REGION = "eu-central-1"
os.environ.pop("AWS_PROFILE", None)
os.environ.update(
    AWS_ACCESS_KEY_ID="testing",
    AWS_SECRET_ACCESS_KEY="testing",
    AWS_REGION=REGION,
    S3_BUCKET="test-bucket",
    JOBS_TABLE="test-jobs",
    SQS_JOBS_URL=f"https://sqs.{REGION}.amazonaws.com/123456789012/test-jobs",
)


@pytest.fixture
def worker(monkeypatch):
    """The worker on fake S3, DynamoDB and SQS. A received job stays hidden for
    1 s and is renewed every 0.2 s, so a job outlasts the timeout in seconds."""
    with mock_aws():
        import worker

        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(
            Bucket=os.environ["S3_BUCKET"],
            CreateBucketConfiguration={"LocationConstraint": REGION},
        )
        table = boto3.resource("dynamodb", region_name=REGION).create_table(
            TableName=os.environ["JOBS_TABLE"],
            KeySchema=[{"AttributeName": "jobId", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "jobId", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        sqs = boto3.client("sqs", region_name=REGION)
        sqs.create_queue(QueueName="test-jobs")
        monkeypatch.setattr(worker, "s3", s3)
        monkeypatch.setattr(worker, "ddb", table)
        monkeypatch.setattr(worker, "sqs", sqs)
        monkeypatch.setattr(worker, "VISIBILITY", 1)
        monkeypatch.setattr(worker, "HEARTBEAT", 0.2)
        yield worker


def receive(worker, status="PENDING") -> dict:
    """Queue job-1 as POST /jobs does and receive it as the worker loop does."""
    worker.ddb.put_item(Item={"jobId": "job-1", "status": status, "s3KeyInput": "uploads/a.mp4"})
    worker.sqs.send_message(
        QueueUrl=worker.QUEUE_URL,
        MessageBody=json.dumps({"jobId": "job-1", "s3KeyInput": "uploads/a.mp4"}),
    )
    return worker.next_message()


def queue_is_empty(worker) -> bool:
    counts = worker.sqs.get_queue_attributes(
        QueueUrl=worker.QUEUE_URL,
        AttributeNames=["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"],
    )["Attributes"]
    return set(counts.values()) == {"0"}


def slow_job(worker, handed_out: list):
    """A 2.5 s job, past the 1 s timeout, that keeps asking the queue for work
    as a second worker would, and records any message it's given."""

    def process(job):
        for _ in range(5):
            time.sleep(0.5)
            resp = worker.sqs.receive_message(QueueUrl=worker.QUEUE_URL, WaitTimeSeconds=0)
            handed_out.extend(resp.get("Messages", []))

    return process


def item(worker) -> dict:
    return worker.ddb.get_item(Key={"jobId": "job-1"})["Item"]


def test_a_job_outlasting_the_visibility_timeout_is_not_handed_out_again(worker, monkeypatch):
    handed_out = []
    monkeypatch.setattr(worker, "process", slow_job(worker, handed_out))

    worker.handle(receive(worker))

    assert handed_out == []
    assert queue_is_empty(worker)  # deleted once done


def test_a_failed_renewal_does_not_stop_the_next_ones(worker, monkeypatch):
    # The network can drop out for a while during an overnight job.
    renew, calls = worker.sqs.change_message_visibility, []

    def network_down_once(**request):
        calls.append(request)
        if len(calls) == 1:
            raise EndpointConnectionError(endpoint_url=worker.QUEUE_URL)
        return renew(**request)

    monkeypatch.setattr(worker.sqs, "change_message_visibility", network_down_once)
    handed_out = []
    monkeypatch.setattr(worker, "process", slow_job(worker, handed_out))

    worker.handle(receive(worker))

    assert handed_out == []


def test_a_completed_job_delivered_again_is_deleted_without_running(worker, monkeypatch):
    # e.g. the delete after it finished was lost, or it ran past SQS's 12 h limit
    monkeypatch.setattr(worker, "run_pipeline", lambda *a, **k: pytest.fail("ran again"))

    worker.handle(receive(worker, status="COMPLETED"))

    assert item(worker)["status"] == "COMPLETED"
    assert queue_is_empty(worker)


def test_progress_is_written_to_the_job_item(worker, monkeypatch):
    during = []

    def pipeline(job_id, s3, bucket, key, progress):
        progress(40)
        during.append(item(worker)["progress"])
        return {"jobId": job_id}, b"output"

    monkeypatch.setattr(worker, "run_pipeline", pipeline)

    worker.handle(receive(worker))

    assert during == [40]
    assert item(worker)["status"] == "COMPLETED"
    assert item(worker)["progress"] == 100


def test_a_failed_progress_write_does_not_fail_the_job(worker, monkeypatch):
    def pipeline(job_id, s3, bucket, key, progress):
        worker.ddb = broken  # the network drops out mid-job
        progress(40)
        worker.ddb = table
        return {"jobId": job_id}, b"output"

    class Broken:
        def update_item(self, **request):
            raise EndpointConnectionError(endpoint_url="https://dynamodb")

    table, broken = worker.ddb, Broken()
    monkeypatch.setattr(worker, "run_pipeline", pipeline)

    worker.handle(receive(worker))

    assert item(worker)["status"] == "COMPLETED"


def test_a_failed_job_is_marked_failed_with_its_error(worker, monkeypatch):
    def pipeline(*args):
        raise ValueError("no frames could be decoded from input.mp4")

    monkeypatch.setattr(worker, "run_pipeline", pipeline)

    worker.handle(receive(worker))

    assert item(worker)["status"] == "FAILED"
    assert item(worker)["error"] == "no frames could be decoded from input.mp4"

# Values for the API and worker environment variables
output "s3_bucket" {
  value = aws_s3_bucket.media.id
}

output "jobs_table" {
  value = aws_dynamodb_table.jobs.name
}

output "sqs_jobs_url" {
  value = aws_sqs_queue.jobs.url
}

output "app_role_arn" {
  value = aws_iam_role.app.arn
}

# Notebook secrets AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY; print the secret
# with `terraform output -raw notebook_secret_access_key`
output "notebook_access_key_id" {
  value = aws_iam_access_key.notebook.id
}

output "notebook_secret_access_key" {
  value     = aws_iam_access_key.notebook.secret
  sensitive = true
}

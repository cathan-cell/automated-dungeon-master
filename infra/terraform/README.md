# Terraform IaC — Automated Dungeon Master (Synthetic Reference Stack)

Provisions a clean, least-privilege Google Cloud reference stack:

- Dedicated Service Account (`google_service_account.dm_agent`)
- Google Cloud Secret Manager secret shell for `GEMINI_API_KEY_SECRET_ID`
- Vertex AI Search (`Discovery Engine`) data store for semantic campaign memory
- Cloud Trace & Cloud Logging IAM roles for OpenTelemetry + structured JSON logs
- Cloud Run v2 Job wired to Secret Manager and Vertex AI Search env vars

## Validate Locally (No Cloud Credentials Required)

```bash
cd infra/terraform
terraform fmt -check
terraform init -backend=false
terraform validate
```

## Deploy (Bring Your Own GCP Project)

```bash
terraform init
terraform plan -var="project_id=YOUR_GCP_PROJECT_ID"
terraform apply -var="project_id=YOUR_GCP_PROJECT_ID"

# Add the API key secret version out-of-band (never commit secrets in tfvars):
echo -n "YOUR_KEY" | gcloud secrets versions add automated-dm-gemini-api-key --data-file=-
```

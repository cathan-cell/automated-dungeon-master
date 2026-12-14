output "service_account_email" {
  description = "Email of the least-privilege service account for the DM agent."
  value       = google_service_account.dm_agent.email
}

output "gemini_api_key_secret_name" {
  description = "Fully qualified Secret Manager resource ID for the Gemini API key."
  value       = google_secret_manager_secret.gemini_api_key.id
}

output "campaign_memory_datastore_name" {
  description = "Vertex AI Search data store resource name for semantic lore memory."
  value       = google_discovery_engine_data_store.campaign_memory.name
}

output "cloud_run_job_name" {
  description = "Cloud Run v2 Job resource name."
  value       = google_cloud_run_v2_job.dm_agent_job.name
}

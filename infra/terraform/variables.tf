variable "project_id" {
  description = "Google Cloud project ID for deploying the Automated DM demo."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run and Vertex AI."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Base name for Cloud Run, Service Account, and observability tags."
  type        = string
  default     = "automated-dungeon-master"
}

variable "container_image" {
  description = "Container image URI built from the repository Dockerfile."
  type        = string
  default     = "us-central1-docker.pkg.dev/example-project/apps/automated-dungeon-master:latest"
}

variable "gemini_api_key_secret_id" {
  description = "Secret Manager secret ID holding the Gemini API key."
  type        = string
  default     = "automated-dm-gemini-api-key"
}

variable "vertex_search_datastore_id" {
  description = "Vertex AI Search data store ID for semantic campaign memory."
  type        = string
  default     = "automated-dm-campaign-memory"
}

variable "vertex_search_location" {
  description = "Vertex AI Search multi-region location (e.g., global, us, eu)."
  type        = string
  default     = "global"
}

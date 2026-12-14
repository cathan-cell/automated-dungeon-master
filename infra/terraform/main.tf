terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# Dedicated least-privilege Service Account for the Automated DM runtime.
resource "google_service_account" "dm_agent" {
  account_id   = "${var.service_name}-sa"
  display_name = "Automated Dungeon Master Agent Service Account"
}

# Dedicated Secret Manager secret shell for the Gemini API key.
# Populate secret versions out-of-band; never commit secret values in IaC.
resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = var.gemini_api_key_secret_id

  replication {
    auto {}
  }

  labels = {
    app = var.service_name
  }
}

resource "google_secret_manager_secret_iam_member" "dm_agent_secret_accessor" {
  secret_id = google_secret_manager_secret.gemini_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.dm_agent.email}"
}

# Vertex AI Search (Discovery Engine) data store for persistent vector campaign memory.
resource "google_discovery_engine_data_store" "campaign_memory" {
  location                    = var.vertex_search_location
  data_store_id               = var.vertex_search_datastore_id
  display_name                = "Automated DM Campaign Memory Store"
  industry_vertical           = "GENERIC"
  content_config              = "CONTENT_REQUIRED"
  solution_types              = ["SOLUTION_TYPE_SEARCH"]
  create_advanced_site_search = false
}

# Observability IAM roles for Cloud Trace (OpenTelemetry) and Structured Logging.
resource "google_project_iam_member" "dm_agent_trace_writer" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.dm_agent.email}"
}

resource "google_project_iam_member" "dm_agent_log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.dm_agent.email}"
}

# Optional Vertex AI user role when running with --backend vertex_ai.
resource "google_project_iam_member" "dm_agent_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.dm_agent.email}"
}

# Serverless Cloud Run Job definition for scheduled or on-demand agent execution.
resource "google_cloud_run_v2_job" "dm_agent_job" {
  name     = var.service_name
  location = var.region

  template {
    template {
      service_account = google_service_account.dm_agent.email

      containers {
        image = var.container_image

        env {
          name  = "GOOGLE_CLOUD_PROJECT"
          value = var.project_id
        }
        env {
          name  = "GOOGLE_CLOUD_LOCATION"
          value = var.region
        }
        env {
          name  = "SECRET_MANAGER_PROJECT"
          value = var.project_id
        }
        env {
          name  = "GEMINI_API_KEY_SECRET_ID"
          value = google_secret_manager_secret.gemini_api_key.secret_id
        }
        env {
          name  = "VERTEX_AI_SEARCH_DATASTORE_ID"
          value = google_discovery_engine_data_store.campaign_memory.data_store_id
        }
        env {
          name  = "VERTEX_AI_SEARCH_LOCATION"
          value = var.vertex_search_location
        }
        env {
          name  = "OTEL_SERVICE_NAME"
          value = var.service_name
        }
      }
    }
  }
}

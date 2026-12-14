variable "subscription_id" {
  type        = string
  description = "Azure subscription ID."
}

variable "location" {
  type        = string
  default     = "centralindia"
  description = "Azure region."
}

variable "image" {
  type        = string
  description = "Container image URI from GHCR (e.g. ghcr.io/vivektmore/swanvik-policy-desk:sha-abcdef1)."
}

variable "bootstrap_api_key" {
  type        = string
  sensitive   = true
  description = "Initial API key registered for write endpoints."
}

variable "provider_kind" {
  type        = string
  default     = "azure"
  description = "LLM/embedding provider: azure or fake."

  validation {
    condition     = contains(["azure", "fake"], var.provider_kind)
    error_message = "provider_kind must be \"azure\" or \"fake\"."
  }
}

variable "azure_openai_endpoint" {
  type        = string
  default     = ""
  description = "Azure OpenAI endpoint URL (required when provider_kind = azure)."
}

variable "azure_openai_api_key" {
  type        = string
  sensitive   = true
  default     = "unused"
  description = "Azure OpenAI API key."
}

variable "github_repo" {
  type        = string
  default     = "vivektmore/swanvik-policy-desk"
  description = "GitHub repository allowed to deploy via OIDC."
}

variable "tags" {
  type = map(string)
  default = {
    project = "swanvik-policy-desk"
    env     = "prod"
    owner   = "vivek"
  }
}

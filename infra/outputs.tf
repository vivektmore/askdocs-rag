output "app_url" {
  value       = "https://${azurerm_container_app.app.ingress[0].fqdn}"
  description = "Public HTTPS URL of the Swanvik Policy Desk Container App."
}

output "azure_client_id" {
  value       = azuread_application.deploy.client_id
  description = "Client ID for GitHub Actions OIDC login."
}

output "azure_tenant_id" {
  value       = data.azuread_client_config.current.tenant_id
  description = "Tenant ID for GitHub Actions OIDC login."
}

output "azure_subscription_id" {
  value       = var.subscription_id
  description = "Subscription ID for GitHub Actions OIDC login."
}

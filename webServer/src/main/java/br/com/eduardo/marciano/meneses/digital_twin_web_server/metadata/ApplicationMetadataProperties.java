package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "application.metadata")
public record ApplicationMetadataProperties(String name) {
}

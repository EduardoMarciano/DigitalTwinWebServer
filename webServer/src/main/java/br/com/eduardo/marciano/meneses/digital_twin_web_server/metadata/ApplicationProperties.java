package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties
public record ApplicationProperties(Application application, Scenario scenario) {

    public record Application(Metadata metadata) {
    }

    public record Metadata(String name) {
    }

    public record Scenario(String id, String name) {
    }
}

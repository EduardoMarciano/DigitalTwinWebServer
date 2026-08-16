package br.com.eduardo.marciano.meneses.digital_twin_web_server.configuration;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties
public record ApplicationConfigurationProperties(Application application, Scenario scenario) {

	public record Application(Metadata metadata, Cache cache) {
	}

	public record Metadata(String name) {
	}

	public record Cache(boolean enabled, String implementation) {

		private static final String HIBERNATE_SECOND_LEVEL_CACHE = "hibernate_second_level_cache";
		private static final String NO_CACHE = "none";

		public Cache {
			String expectedImplementation = enabled ? HIBERNATE_SECOND_LEVEL_CACHE : NO_CACHE;
			if (!expectedImplementation.equals(implementation)) {
				throw new IllegalArgumentException(
						"application.cache.implementation must be " + expectedImplementation
								+ " when application.cache.enabled is " + enabled
				);
			}
		}
	}

	public record Scenario(String id, String name) {
	}
}

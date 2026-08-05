package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.health;

import java.time.OffsetDateTime;

public record HealthResponse(
		String status,
		OffsetDateTime timestamp,
		String application
) {
}

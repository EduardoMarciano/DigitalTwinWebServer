package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import java.time.LocalDateTime;

public record AuthorResponse(
		Long id,
        String name,
		String email,
		LocalDateTime createdAt,
		LocalDateTime updatedAt) {
}

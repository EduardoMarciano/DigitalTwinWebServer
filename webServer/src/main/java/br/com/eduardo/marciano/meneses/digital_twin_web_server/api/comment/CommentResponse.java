package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import java.time.LocalDateTime;

public record CommentResponse(
		Long id,
		String body,
		Long authorId,
		Long articleId,
		LocalDateTime createdAt,
		LocalDateTime updatedAt) {
}

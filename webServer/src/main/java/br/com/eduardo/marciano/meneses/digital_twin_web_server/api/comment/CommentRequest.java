package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

public record CommentRequest(
		Long id,
		String body,
		Long authorId,
		Long articleId) {
}

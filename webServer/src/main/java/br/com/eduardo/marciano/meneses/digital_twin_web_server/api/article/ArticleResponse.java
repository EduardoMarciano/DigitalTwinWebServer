package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagResponse;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Set;

public record ArticleResponse(
		Long id,
		String slug,
		String title,
		String description,
		String body,
		Long authorId,
        List<TagResponse> tags,
		LocalDateTime createdAt,
		LocalDateTime updatedAt) {
}

package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest;

import java.util.Set;

public record ArticleRequest(
		Long id,
		String slug,
		String title,
		String description,
		String body,
        AuthorRequest author,
        Set<TagRequest> tags) {
}

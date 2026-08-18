package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;

public record CommentRequest(
		Long id,
		String body,
        AuthorRequest author,
        ArticleRequest article) {
}

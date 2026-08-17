package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import org.springframework.stereotype.Component;

@Component
public class CommentConverter {

	public CommentResponse toDTO(Comment comment) {
		if (comment == null) {
			return null;
		}
		Long authorId = comment.getAuthor() == null ? null : comment.getAuthor().getId();
		Long articleId = comment.getArticle() == null ? null : comment.getArticle().getId();
		return new CommentResponse(
				comment.getId(),
				comment.getBody(),
				authorId,
				articleId,
				comment.getCreatedAt(),
				comment.getUpdatedAt());
	}

	public Comment toEntity(CommentRequest request) {
		if (request == null) {
			return null;
		}
		Author author = request.authorId() == null ? null : new Author(request.authorId());
		Article article = request.articleId() == null ? null : new Article(request.articleId());
		return new Comment(request.id(), request.body(), author, article);
	}
}

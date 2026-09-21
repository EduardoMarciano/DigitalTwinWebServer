package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleService;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService;
import jakarta.persistence.EntityNotFoundException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;


@Component
public class CommentConverter {

	@Autowired
	private AuthorService authorService;

	@Autowired
	private ArticleService articleService;

	@Transactional
	public CommentResponse toDTO(Comment comment) {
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

	@Transactional
	public Comment toEntity(CommentRequest request) {
        ArticleRequest requestArticle = request.article();
        if (requestArticle == null || requestArticle.id() == null) {
            throw new IllegalArgumentException("A comment request must provide an article id");
        }
        Article article = this.articleService.findEntityById(requestArticle.id());
        Author author = this.authorService.findEntityByRequestAuthor(request.author());
        if (author == null) {
            throw new EntityNotFoundException("The author could not be found.");
        }
		return new Comment(request.id(), request.body(), author, article);
	}
}

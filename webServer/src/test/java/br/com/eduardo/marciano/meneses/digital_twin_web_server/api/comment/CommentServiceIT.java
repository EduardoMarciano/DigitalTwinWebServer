package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRepository;
import jakarta.persistence.EntityNotFoundException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.hibernate.TransientPropertyValueException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.dao.InvalidDataAccessApiUsageException;
import org.springframework.jdbc.core.JdbcTemplate;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:comment-service;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.open-in-view=false",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class CommentServiceIT {

	@Autowired
	private CommentService commentService;

	@Autowired
	private CommentRepository commentRepository;

	@Autowired
	private ArticleRepository articleRepository;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private JdbcTemplate jdbcTemplate;

	private Author author;
	private Article article;

	@BeforeEach
	void prepareDatabase() {
		this.commentRepository.deleteAll();
		this.articleRepository.deleteAll();
		this.authorRepository.deleteAll();
		this.author = this.authorRepository.save(new Author(null, "Eduardo", "eduardo@example.com"));
		this.article = new Article();
		this.article.setSlug("article-slug");
		this.article.setTitle("Article title");
		this.article.setDescription("Article description");
		this.article.setBody("Article body");
		this.article.setAuthor(this.author);
		this.article = this.articleRepository.save(this.article);
	}

	@Test
	void createsListsReplacesUpdatesAndDeletesComment() {
		CommentResponse created = this.commentService.create(
				new CommentRequest(null, "First body", this.author.getId(), this.article.getId()));
		CommentResponse replaced = this.commentService.replace(
				new CommentRequest(created.id(), "Replacement body", this.author.getId(), this.article.getId()));
		CommentResponse updated = this.commentService.update(
				new CommentRequest(created.id(), "Updated body", null, null));

		List<CommentResponse> comments = this.commentService.findByArticleId(this.article.getId());
		assertThat(comments).hasSize(1);
		assertThat(comments.getFirst().id()).isEqualTo(updated.id());
		assertThat(comments.getFirst().body()).isEqualTo("Updated body");
		assertThat(comments.getFirst().authorId()).isEqualTo(updated.authorId());
		assertThat(comments.getFirst().articleId()).isEqualTo(updated.articleId());
		assertThat(comments.getFirst().createdAt()).isEqualTo(updated.createdAt());
		assertThat(comments.getFirst().updatedAt()).isAfterOrEqualTo(updated.updatedAt());
		assertThat(replaced.body()).isEqualTo("Replacement body");
		assertThat(updated.body()).isEqualTo("Updated body");
		assertThat(updated.authorId()).isEqualTo(this.author.getId());
		this.commentService.delete(created.id());
		assertThat(this.commentRepository.findById(created.id())).isEmpty();
	}

	@Test
	void continuesIdentityGenerationAfterReplacingCommentWithAssignedIdentifier() {
		this.jdbcTemplate.execute("ALTER TABLE comments ALTER COLUMN id RESTART WITH 1");

		CommentResponse assigned = this.commentService.replace(
				new CommentRequest(5L, "Assigned comment", this.author.getId(), this.article.getId()));
		CommentResponse generated = this.commentService.create(
				new CommentRequest(null, "Generated comment", this.author.getId(), this.article.getId()));

		assertThat(assigned.id()).isEqualTo(5L);
		assertThat(generated.id()).isEqualTo(6L);
	}

	@Test
	void returnsNullWhenUpdatingUnknownComment() {
		CommentResponse response = this.commentService.update(new CommentRequest(999L, "Body", null, null));

		assertThat(response).isNull();
		assertThat(this.commentRepository.findById(999L)).isEmpty();
	}

	@Test
	void rejectsUnknownAuthorArticleAndComment() {
		assertThatThrownBy(
				() -> this.commentService.create(new CommentRequest(null, "Body", 999L, this.article.getId())))
				.isInstanceOf(InvalidDataAccessApiUsageException.class)
				.hasRootCauseInstanceOf(TransientPropertyValueException.class);
		assertThatThrownBy(
				() -> this.commentService.create(new CommentRequest(null, "Body", this.author.getId(), 999L)))
				.isInstanceOf(InvalidDataAccessApiUsageException.class)
				.hasRootCauseInstanceOf(TransientPropertyValueException.class);
		assertThatThrownBy(() -> this.commentService.delete(999L))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Comment not found: 999");
	}
}

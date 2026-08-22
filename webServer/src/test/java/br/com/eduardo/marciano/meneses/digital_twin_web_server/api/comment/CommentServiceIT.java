package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import jakarta.persistence.EntityNotFoundException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.jdbc.core.JdbcTemplate;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:comment-service;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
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
				new CommentRequest(null, "First body", this.authorRequest(), this.articleRequest()));
		Long initialVersion = this.commentRepository.findById(created.id()).orElseThrow().getVersion();
		CommentResponse replaced = this.commentService.replace(
				new CommentRequest(created.id(), "Replacement body", this.authorRequest(), this.articleRequest()));
		CommentResponse updated = this.commentService.update(
				new CommentRequest(created.id(), "Updated body", null, null));
		Long updatedVersion = this.commentRepository.findById(created.id()).orElseThrow().getVersion();

		List<CommentResponse> comments = this.commentService.findByArticleId(this.article.getId());
		assertThat(initialVersion).isZero();
		assertThat(updatedVersion).isEqualTo(2L);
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
				new CommentRequest(5L, "Assigned comment", this.authorRequest(), this.articleRequest()));
		CommentResponse generated = this.commentService.create(
				new CommentRequest(null, "Generated comment", this.authorRequest(), this.articleRequest()));

		assertThat(assigned.id()).isEqualTo(5L);
		assertThat(generated.id()).isEqualTo(6L);
	}

	@Test
	void rejectsUpdatingUnknownComment() {
		assertThatThrownBy(() -> this.commentService.update(new CommentRequest(999L, "Body", null, null)))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Comment was not found: 999");
		assertThat(this.commentRepository.findById(999L)).isEmpty();
	}

	@Test
	void rejectsUnknownAuthorArticleAndComment() {
		assertThatThrownBy(
				() -> this.commentService.create(new CommentRequest(
						null, "Body", new AuthorRequest(999L, null, null), this.articleRequest())))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Author not found: 999");
		assertThatThrownBy(
				() -> this.commentService.create(new CommentRequest(
						null, "Body", this.authorRequest(), new ArticleRequest(999L, null, null, null, null, null, null))))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Article not found: 999");
		assertThatThrownBy(() -> this.commentService.delete(999L))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Comment was not found: 999");
	}

	private AuthorRequest authorRequest() {
		return new AuthorRequest(this.author.getId(), null, null);
	}

	private ArticleRequest articleRequest() {
		return new ArticleRequest(this.article.getId(), null, null, null, null, null, null);
	}
}

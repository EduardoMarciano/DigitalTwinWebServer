package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import jakarta.persistence.EntityManagerFactory;
import org.hibernate.SessionFactory;
import org.hibernate.stat.CacheRegionStatistics;
import org.hibernate.stat.Statistics;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.util.List;
import java.util.function.Supplier;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:comment-cache;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=true",
		"application.cache.implementation=hibernate_second_level_cache"
})
class CommentCacheIT {

	@Autowired
	private CommentService commentService;

	@Autowired
	private CommentRepository commentRepository;

	@Autowired
	private ArticleRepository articleRepository;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@Autowired
	private PlatformTransactionManager transactionManager;

	private SessionFactory sessionFactory;
	private Statistics statistics;
	private Author author;
	private Article article;
	private Long commentId;

	@BeforeEach
	void prepareDatabaseAndCache() {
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
		this.commentId = this.commentService.create(this.request(null, "First body")).id();
		this.sessionFactory = this.entityManagerFactory.unwrap(SessionFactory.class);
		this.sessionFactory.getCache().evictAllRegions();
		this.statistics = this.sessionFactory.getStatistics();
		this.statistics.clear();
	}

	@Test
	void servesCommentFromTheCommentRegionAcrossTransactions() {
		Comment first = this.findEntityById();
		Comment second = this.findEntityById();

		assertThat(first.getBody()).isEqualTo("First body");
		assertThat(second.getBody()).isEqualTo("First body");
		assertThat(this.statistics.getEntityLoadCount()).isEqualTo(1);
		assertThat(this.commentRegion().getMissCount()).isEqualTo(1);
		assertThat(this.commentRegion().getPutCount()).isEqualTo(1);
		assertThat(this.commentRegion().getHitCount()).isEqualTo(1);
	}

	@Test
	void servesTheArticleCommentsFromTheQueryCacheWithoutTouchingTheDatabase() {
		this.findByArticleId();
		this.statistics.clear();

		List<CommentResponse> cached = this.findByArticleId();

		assertThat(cached).extracting(CommentResponse::id).containsExactly(this.commentId);
		assertThat(this.statistics.getQueryCacheMissCount()).isZero();
		assertThat(this.statistics.getQueryCacheHitCount()).isPositive();
		assertThat(this.statistics.getPrepareStatementCount()).isZero();
	}

	@Test
	void invalidatesTheCachedArticleCommentsWhenAnotherCommentIsCreated() {
		this.findByArticleId();
		this.commentService.create(this.request(null, "Second body"));
		this.statistics.clear();

		List<CommentResponse> reloaded = this.findByArticleId();

		assertThat(reloaded).extracting(CommentResponse::body).containsExactly("First body", "Second body");
		assertThat(this.statistics.getQueryCacheHitCount()).isZero();
		assertThat(this.statistics.getQueryCacheMissCount()).isPositive();
	}

	@Test
	void refreshesTheCachedCommentAfterItIsUpdated() {
		this.findByArticleId();
		this.commentService.update(new CommentRequest(this.commentId, "Updated body", null, null));
		this.statistics.clear();

		Comment reloaded = this.findEntityById();

		assertThat(reloaded.getBody()).isEqualTo("Updated body");
		assertThat(this.statistics.getEntityLoadCount()).isZero();
		assertThat(this.commentRegion().getHitCount()).isEqualTo(1);
		assertThat(this.commentRegion().getMissCount()).isZero();
	}

	private CacheRegionStatistics commentRegion() {
		return this.statistics.getDomainDataRegionStatistics("comment");
	}

	private Comment findEntityById() {
		return this.inTransaction(() -> this.commentService.findEntityById(this.commentId));
	}

	private List<CommentResponse> findByArticleId() {
		return this.inTransaction(() -> this.commentService.findByArticleId(this.article.getId()));
	}

	private CommentRequest request(Long id, String body) {
		return new CommentRequest(
				id,
				body,
				new AuthorRequest(this.author.getId(), null, null),
				new ArticleRequest(this.article.getId(), null, null, null, null, null, null));
	}

	private <T> T inTransaction(Supplier<T> work) {
		return new TransactionTemplate(this.transactionManager).execute(status -> work.get());
	}
}

package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagResponse;
import jakarta.persistence.EntityManagerFactory;
import org.hibernate.SessionFactory;
import org.hibernate.stat.CacheRegionStatistics;
import org.hibernate.stat.Statistics;
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.util.Set;
import java.util.function.Supplier;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:article-cache;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=true",
		"application.cache.implementation=hibernate_second_level_cache"
})
class ArticleCacheIT {

	@Autowired
	private ArticleService articleService;

	@Autowired
	private ArticleRepository articleRepository;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@Autowired
	private PlatformTransactionManager transactionManager;

	private SessionFactory sessionFactory;
	private Statistics statistics;
	private Author author;
	private Tag tag;
	private Long articleId;

	@BeforeEach
	void prepareDatabaseAndCache() {
		this.articleRepository.deleteAll();
		this.tagRepository.deleteAll();
		this.authorRepository.deleteAll();
		this.author = this.authorRepository.save(new Author(null, "Eduardo", "eduardo@example.com"));
		this.tag = this.tagRepository.save(new Tag(null, "spring-boot"));
		this.articleId = this.save(null, "spring-introduction").getId();
		this.sessionFactory = this.entityManagerFactory.unwrap(SessionFactory.class);
		this.sessionFactory.getCache().evictAllRegions();
		this.statistics = this.sessionFactory.getStatistics();
		this.statistics.clear();
	}

	@Test
	void servesArticleAndItsTagsFromTheSecondLevelCacheAcrossTransactions() {
		ArticleResponse first = this.findById();
		ArticleResponse second = this.findById();

		assertThat(second).isEqualTo(first);
		assertThat(second.tags()).extracting(TagResponse::id).containsExactlyInAnyOrder(this.tag.getId());
		assertThat(this.region("article").getMissCount()).isEqualTo(1);
		assertThat(this.region("article").getPutCount()).isEqualTo(1);
		assertThat(this.region("article").getHitCount()).isEqualTo(1);
		assertThat(this.region("article-tags").getMissCount()).isEqualTo(1);
		assertThat(this.region("article-tags").getPutCount()).isEqualTo(1);
		assertThat(this.region("article-tags").getHitCount()).isEqualTo(1);
		assertThat(this.region("tag").getHitCount()).isEqualTo(1);
	}

	@Test
	void readsTheWholeArticleWithoutTouchingTheDatabaseOnTheSecondTransaction() {
		this.findById();
		this.statistics.clear();

		ArticleResponse cached = this.findById();

		assertThat(cached.tags()).extracting(TagResponse::id).containsExactlyInAnyOrder(this.tag.getId());
		assertThat(this.statistics.getEntityLoadCount()).isZero();
		assertThat(this.statistics.getCollectionLoadCount()).isZero();
		assertThat(this.statistics.getPrepareStatementCount()).isZero();
	}

	@Test
	void servesTheArticlePageFromTheQueryCacheWithoutTouchingTheDatabase() {
		this.findAll();
		this.statistics.clear();

		Page<@NonNull ArticleResponse> cached = this.findAll();

		assertThat(cached.getContent()).extracting(ArticleResponse::id).containsExactly(this.articleId);
		assertThat(this.statistics.getQueryCacheMissCount()).isZero();
		assertThat(this.statistics.getQueryCacheHitCount()).isPositive();
		assertThat(this.statistics.getPrepareStatementCount()).isZero();
	}

	@Test
	void servesTheArticleSearchFromTheQueryCacheWithoutTouchingTheDatabase() {
		this.search();
		this.statistics.clear();

		Page<@NonNull ArticleResponse> cached = this.search();

		assertThat(cached.getContent()).extracting(ArticleResponse::id).containsExactly(this.articleId);
		assertThat(this.statistics.getQueryCacheMissCount()).isZero();
		assertThat(this.statistics.getQueryCacheHitCount()).isPositive();
		assertThat(this.statistics.getPrepareStatementCount()).isZero();
	}

	@Test
	void invalidatesTheCachedArticlePageWhenAnotherArticleIsCreated() {
		this.findAll();
		this.save(null, "second-article");
		this.statistics.clear();

		Page<@NonNull ArticleResponse> reloaded = this.findAll();

		assertThat(reloaded.getTotalElements()).isEqualTo(2);
		assertThat(this.statistics.getQueryCacheHitCount()).isZero();
		assertThat(this.statistics.getQueryCacheMissCount()).isPositive();
	}

	@Test
	void refreshesTheCachedArticleAfterItIsRewritten() {
		this.findById();
		this.retitle("New title");
		this.statistics.clear();

		ArticleResponse reloaded = this.findById();

		assertThat(reloaded.title()).isEqualTo("New title");
		assertThat(this.statistics.getEntityLoadCount()).isZero();
		assertThat(this.region("article").getHitCount()).isEqualTo(1);
		assertThat(this.region("article").getMissCount()).isZero();
	}

	private CacheRegionStatistics region(String name) {
		return this.statistics.getDomainDataRegionStatistics(name);
	}

	private ArticleResponse findById() {
		return this.inTransaction(() -> this.articleService.findById(this.articleId));
	}

	private Page<@NonNull ArticleResponse> findAll() {
		return this.inTransaction(() -> this.articleService.findAll(PageRequest.of(0, 10)));
	}

	private Page<@NonNull ArticleResponse> search() {
		return this.inTransaction(() -> this.articleService.search(
				new ArticleRequest(
						null,
						null,
						"INTRODUCTION",
						null,
						null,
						new AuthorRequest(this.author.getId(), null, null),
						Set.of(new TagRequest(this.tag.getId(), null))),
				PageRequest.of(0, 10)));
	}

	private Article save(Long id, String slug) {
		return this.articleRepository.save(new Article(
				id,
				slug,
				"Spring Introduction",
				"Spring Boot article description",
				"Full Spring Boot article body",
				this.author,
				Set.of(this.tag)));
	}

	private void retitle(String title) {
		this.inTransaction(() -> {
			Article article = this.articleRepository.findById(this.articleId).orElseThrow();
			article.setTitle(title);
			return this.articleRepository.save(article);
		});
	}

	private <T> T inTransaction(Supplier<T> work) {
		return new TransactionTemplate(this.transactionManager).execute(status -> work.get());
	}
}

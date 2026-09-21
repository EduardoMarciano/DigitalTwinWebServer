package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest;
import jakarta.persistence.EntityNotFoundException;
import jakarta.persistence.EntityManagerFactory;
import org.hibernate.SessionFactory;
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.jdbc.core.JdbcTemplate;

import java.util.List;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:article-service;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class ArticleServiceIT {

	@Autowired
	private ArticleService articleService;

	@Autowired
	private ArticleRepository articleRepository;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private JdbcTemplate jdbcTemplate;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	private Author author;
	private Tag tag;

	@BeforeEach
	void prepareDatabase() {
		this.articleRepository.deleteAll();
		this.tagRepository.deleteAll();
		this.authorRepository.deleteAll();
		this.author = this.authorRepository.save(new Author(null, "Eduardo", "eduardo@example.com"));
		this.tag = this.tagRepository.save(new Tag(null, "spring-boot"));
	}

	@Test
	void findsListsAndSearchesArticleWithRelations() {
		Article persisted = this.save(null, "spring-introduction");

		ArticleResponse found = this.articleService.findById(persisted.getId());
		Page<@NonNull ArticleResponse> listed = this.articleService.findAll(PageRequest.of(0, 10));
		Page<@NonNull ArticleResponse> searched = this.articleService.search(
				new ArticleRequest(
						persisted.getId(),
						"spring-introduction",
						"INTRODUCTION",
						"boot article",
						"spring boot",
						new AuthorRequest(this.author.getId(), null, null),
						Set.of(new TagRequest(this.tag.getId(), null))),
				PageRequest.of(0, 10));

		assertThat(found.createdAt()).isNotNull();
		assertThat(found.authorId()).isEqualTo(this.author.getId());
		assertThat(found.tags()).extracting("id").containsExactlyInAnyOrder(this.tag.getId());
		assertThat(listed.getContent()).containsExactly(found);
		assertThat(searched.getContent()).containsExactly(found);
	}

	@Test
	void reportsUnknownArticle() {
		assertThat(this.articleService.findById(999L)).isNull();
		assertThatThrownBy(() -> this.articleService.findEntityById(999L))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Article not found: 999");
	}

	@Test
	void continuesIdentityGenerationAfterPersistingArticleWithAssignedIdentifier() {
		this.jdbcTemplate.execute("ALTER TABLE articles ALTER COLUMN id RESTART WITH 1");

		Article first = this.save(null, "first-article");
		Article second = this.save(null, "second-article");
		Article third = this.save(null, "third-article");
		Article fifth = this.save(5L, "fifth-article");
		Article sixth = this.save(null, "sixth-article");

		assertThat(List.of(first.getId(), second.getId(), third.getId())).containsExactly(1L, 2L, 3L);
		assertThat(fifth.getId()).isEqualTo(5L);
		assertThat(sixth.getId()).isEqualTo(6L);
	}

	@Test
	void fetchesArticleTagsInOneBatch() {
		this.save(null, "first-batched-article");
		this.save(null, "second-batched-article");
		this.save(null, "third-batched-article");
		var statistics = this.entityManagerFactory
				.unwrap(SessionFactory.class)
				.getStatistics();
		statistics.clear();

		Page<@NonNull ArticleResponse> page =
				this.articleService.findAll(PageRequest.of(0, 10));

		assertThat(page).hasSize(3);
		assertThat(statistics.getCollectionFetchCount()).isEqualTo(1);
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
}

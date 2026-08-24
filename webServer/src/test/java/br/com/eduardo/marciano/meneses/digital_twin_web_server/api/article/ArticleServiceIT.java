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
	void createsFindsListsAndSearchesArticleWithRelations() {
		ArticleResponse created = this.articleService.create(this.request(null, "spring-introduction"));
		ArticleResponse found = this.articleService.findById(created.id());
        Page<@NonNull ArticleResponse> listed = this.articleService.findAll(PageRequest.of(0, 10));
        Page<@NonNull ArticleResponse> searched = this.articleService.search(
				new ArticleRequest(
						created.id(),
						"spring-introduction",
						"INTRODUCTION",
						"boot article",
						"spring boot",
						new AuthorRequest(this.author.getId(), null, null),
						Set.of(new TagRequest(this.tag.getId(), null))),
				PageRequest.of(0, 10));

		assertThat(created.id()).isNotNull();
		assertThat(created.createdAt()).isNotNull();
		assertThat(created.authorId()).isEqualTo(this.author.getId());
		assertThat(created.tags()).extracting("id").containsExactlyInAnyOrder(this.tag.getId());
		assertThat(found.tags())
				.flatExtracting(tag -> tag.articlesIds())
				.containsExactly(created.id());
		assertThat(listed.getContent()).containsExactly(found);
		assertThat(searched.getContent()).containsExactly(found);
	}

	@Test
	void partiallyUpdatesAndDeletesArticle() {
		ArticleResponse created = this.articleService.create(this.request(null, "old-slug"));
		Long initialVersion = this.articleRepository.findById(created.id()).orElseThrow().getVersion();

		ArticleResponse updated = this.articleService.update(
				new ArticleRequest(created.id(), null, "New title", null, null, null, Set.of()));
		Long updatedVersion = this.articleRepository.findById(created.id()).orElseThrow().getVersion();
		this.articleService.delete(created.id());

		assertThat(initialVersion).isZero();
		assertThat(updatedVersion).isEqualTo(1L);
		assertThat(updated.slug()).isEqualTo("old-slug");
		assertThat(updated.title()).isEqualTo("New title");
		assertThat(updated.authorId()).isEqualTo(this.author.getId());
		assertThat(updated.tags()).isEmpty();
		assertThat(this.articleRepository.findById(created.id())).isEmpty();
	}

	@Test
	void collapsesRepeatedReferencesToTheSameTagIntoASingleTag() {
		ArticleResponse created = this.articleService.create(new ArticleRequest(
				null,
				"repeated-tags",
				"Spring Introduction",
				"Spring Boot article description",
				"Full Spring Boot article body",
				new AuthorRequest(this.author.getId(), null, null),
				Set.of(
						new TagRequest(this.tag.getId(), null),
						new TagRequest(this.tag.getId(), this.tag.getName()))));

		assertThat(created.tags()).hasSize(1);
		assertThat(created.tags()).extracting("id").containsExactlyInAnyOrder(this.tag.getId());
		assertThat(this.articleService.findById(created.id()).tags()).hasSize(1);
	}

	@Test
	void rejectsUpdatingAndDeletingUnknownArticle() {
		ArticleRequest request = new ArticleRequest(999L, null, "New title", null, null, null, null);

		assertThat(this.articleService.findById(999L)).isNull();
		assertThatThrownBy(() -> this.articleService.update(request))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Article not found.");
		assertThatThrownBy(() -> this.articleService.delete(999L))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Article not found: 999");
	}

	@Test
	void createsArticleDuringReplaceWhenIdentifierDoesNotExist() {
		ArticleResponse created = this.articleService.replace(this.request(999L, "created-by-replace"));

		assertThat(created.id()).isEqualTo(999L);
		assertThat(this.articleRepository.findById(999L)).isPresent();
	}

	@Test
	void continuesIdentityGenerationAfterCreatingArticleWithAssignedIdentifier() {
        this.jdbcTemplate.execute("ALTER TABLE articles ALTER COLUMN id RESTART WITH 1");

        ArticleResponse first = this.articleService.create(this.request(null, "first-article"));
		ArticleResponse second = this.articleService.create(this.request(null, "second-article"));
		ArticleResponse third = this.articleService.create(this.request(null, "third-article"));
		ArticleResponse fifth = this.articleService.replace(this.request(5L, "fifth-article"));
		ArticleResponse sixth = this.articleService.create(this.request(null, "sixth-article"));
		ArticleResponse seventh = this.articleService.create(this.request(null, "seventh-article"));
		ArticleResponse eighth = this.articleService.create(this.request(null, "eighth-article"));

		assertThat(List.of(first.id(), second.id(), third.id())).containsExactly(1L, 2L, 3L);
		assertThat(fifth.id()).isEqualTo(5L);
		assertThat(List.of(sixth.id(), seventh.id(), eighth.id())).containsExactly(6L, 7L, 8L);
	}

	@Test
	void fetchesArticleTagsAndTagArticlesInOneBatchEach() {
		this.articleService.create(this.request(null, "first-batched-article"));
		this.articleService.create(this.request(null, "second-batched-article"));
		this.articleService.create(this.request(null, "third-batched-article"));
		var statistics = this.entityManagerFactory
				.unwrap(SessionFactory.class)
				.getStatistics();
		statistics.clear();

		Page<@NonNull ArticleResponse> page =
				this.articleService.findAll(PageRequest.of(0, 10));

		assertThat(page).hasSize(3);
		assertThat(statistics.getCollectionFetchCount()).isEqualTo(2);
	}

	private ArticleRequest request(Long id, String slug) {
		return new ArticleRequest(
				id,
				slug,
				"Spring Introduction",
				"Spring Boot article description",
				"Full Spring Boot article body",
				new AuthorRequest(this.author.getId(), null, null),
				Set.of(new TagRequest(this.tag.getId(), this.tag.getName())));
	}
}

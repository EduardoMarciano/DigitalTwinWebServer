package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRepository;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRepository;
import jakarta.persistence.EntityManagerFactory;
import jakarta.persistence.OptimisticLockException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Sort;
import org.springframework.jdbc.core.JdbcTemplate;

import java.util.HashSet;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:tag-service;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class TagServiceIT {

	@Autowired
	private TagService tagService;

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private ArticleRepository articleRepository;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private JdbcTemplate jdbcTemplate;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@BeforeEach
	void clearTags() {
		this.articleRepository.deleteAll();
		this.tagRepository.deleteAll();
		this.authorRepository.deleteAll();
	}

	@Test
	void persistsTag() {
		TagResponse response = this.tagService.create(new TagRequest(null, "spring-boot"));

		assertThat(response.id()).isNotNull();
		assertThat(response.name()).isEqualTo("spring-boot");
		assertThat(this.tagRepository.findById(response.id())).get().extracting(Tag::getName).isEqualTo("spring-boot");
	}

	@Test
	void continuesIdentityGenerationAfterCreatingTagWithAssignedIdentifier() {
		this.jdbcTemplate.execute("ALTER TABLE tags ALTER COLUMN id RESTART WITH 1");

		TagResponse first = this.tagService.create(new TagRequest(null, "first-tag"));
		TagResponse fifth = this.tagService.create(new TagRequest(5L, "fifth-tag"));
		TagResponse sixth = this.tagService.create(new TagRequest(null, "sixth-tag"));

		assertThat(first.id()).isEqualTo(1L);
		assertThat(fifth.id()).isEqualTo(5L);
		assertThat(sixth.id()).isEqualTo(6L);
	}

	@Test
	void rejectsDuplicateName() {
		this.tagService.create(new TagRequest(null, "spring-boot"));

		assertThatThrownBy(() -> this.tagService.create(new TagRequest(null, "spring-boot")))
				.isInstanceOf(DataIntegrityViolationException.class);
		assertThat(this.tagRepository.count()).isEqualTo(1);
	}

	@Test
	void listsTagsWithPagination() {
		Tag first = this.tagRepository.save(new Tag(null, "first-tag"));
		Tag second = this.tagRepository.save(new Tag(null, "second-tag"));

		Page<TagResponse> response = this.tagService.findAll(
				PageRequest.of(0, 1, Sort.by("id")));

		assertThat(response.getContent()).containsExactly(new TagResponse(first.getId(), "first-tag"));
		assertThat(response.getTotalElements()).isEqualTo(2);
		assertThat(response.getTotalPages()).isEqualTo(2);
		assertThat(second.getId()).isGreaterThan(first.getId());
	}

	@Test
	void updatesOnlyTagNameAndPreservesArticleAssociation() {
		Author author = this.authorRepository.save(
				new Author(null, "Eduardo", "eduardo@example.com"));
		Tag tag = this.tagRepository.save(new Tag(null, "spring-boot"));
		Article article = this.articleRepository.save(this.article(
				"first", author, new HashSet<>(Set.of(tag))));
		Long initialVersion = this.tagRepository.findById(tag.getId()).orElseThrow().getVersion();

		TagResponse response = this.tagService.update(
				tag.getId(), new TagRequest(null, "analysis-0001"));
		Long updatedVersion = this.tagRepository.findById(tag.getId()).orElseThrow().getVersion();

		assertThat(response.name()).isEqualTo("analysis-0001");
		assertThat(initialVersion).isZero();
		assertThat(updatedVersion).isEqualTo(1L);
		assertThat(this.tagRepository.findById(tag.getId()))
				.get()
				.extracting(Tag::getName)
				.isEqualTo("analysis-0001");
		assertThat(this.jdbcTemplate.queryForObject(
				"SELECT COUNT(*) FROM article_tags WHERE article_id = ? AND tag_id = ?",
				Integer.class,
				article.getId(),
				tag.getId())).isEqualTo(1);
	}

	@Test
	void rejectsAStaleConcurrentUpdate() {
		Tag tag = this.tagRepository.save(new Tag(null, "spring-boot"));
		var firstEntityManager = this.entityManagerFactory.createEntityManager();
		var secondEntityManager = this.entityManagerFactory.createEntityManager();
		try {
			firstEntityManager.getTransaction().begin();
			secondEntityManager.getTransaction().begin();
			Tag firstCopy = firstEntityManager.find(Tag.class, tag.getId());
			Tag staleCopy = secondEntityManager.find(Tag.class, tag.getId());
			firstCopy.setName("analysis-0001");
			staleCopy.setName("help-0001");

			firstEntityManager.getTransaction().commit();

			assertThatThrownBy(() -> secondEntityManager.getTransaction().commit())
					.hasCauseInstanceOf(OptimisticLockException.class);
		} finally {
			firstEntityManager.close();
			secondEntityManager.close();
		}
	}

	@Test
	void reportsUnknownTagIdentifier() {
		assertThatThrownBy(() -> this.tagService.update(
				999L, new TagRequest(null, "analysis-0999")))
				.isInstanceOf(jakarta.persistence.EntityNotFoundException.class)
				.hasMessage("Tag not found: 999");
	}

	private Article article(String slug, Author author, Set<Tag> tags) {
		return new Article(
				null,
				slug,
				"Title " + slug,
				"Description " + slug,
				"Body " + slug,
				author,
				tags);
	}
}

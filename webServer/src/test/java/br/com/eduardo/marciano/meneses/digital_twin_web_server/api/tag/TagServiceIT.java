package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRepository;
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
	void continuesIdentityGenerationAfterPersistingTagWithAssignedIdentifier() {
		this.jdbcTemplate.execute("ALTER TABLE tags ALTER COLUMN id RESTART WITH 1");

		Tag first = this.tagRepository.save(new Tag(null, "first-tag"));
		Tag fifth = this.tagRepository.save(new Tag(5L, "fifth-tag"));
		Tag sixth = this.tagRepository.save(new Tag(null, "sixth-tag"));

		assertThat(first.getId()).isEqualTo(1L);
		assertThat(fifth.getId()).isEqualTo(5L);
		assertThat(sixth.getId()).isEqualTo(6L);
	}

	@Test
	void rejectsDuplicateName() {
		this.tagRepository.save(new Tag(null, "spring-boot"));

		assertThatThrownBy(() -> this.tagRepository.save(new Tag(null, "spring-boot")))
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
}

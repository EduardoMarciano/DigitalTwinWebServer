package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.jdbc.core.JdbcTemplate;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:tag-service;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.open-in-view=false",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class TagServiceIT {

	@Autowired
	private TagService tagService;

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private JdbcTemplate jdbcTemplate;

	@BeforeEach
	void clearTags() {
		this.tagRepository.deleteAll();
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
}

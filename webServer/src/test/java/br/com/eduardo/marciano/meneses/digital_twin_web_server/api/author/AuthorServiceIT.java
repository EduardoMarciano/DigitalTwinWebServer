package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.jdbc.core.JdbcTemplate;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:author-service;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.open-in-view=false",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class AuthorServiceIT {

	@Autowired
	private AuthorService authorService;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private JdbcTemplate jdbcTemplate;

	@BeforeEach
	void clearAuthors() {
		this.authorRepository.deleteAll();
	}

	@Test
	void persistsAuthorAndReturnsGeneratedFields() {
		AuthorResponse response = this.authorService.create(new AuthorRequest(null, "Eduardo Meneses", "eduardo@example.com"));

		assertThat(response.id()).isNotNull();
		assertThat(response.name()).isEqualTo("Eduardo Meneses");
		assertThat(response.email()).isEqualTo("eduardo@example.com");
		assertThat(response.createdAt()).isNotNull();
		assertThat(response.updatedAt()).isNotNull();
		assertThat(response.updatedAt()).isAfterOrEqualTo(response.createdAt());
		assertThat(this.authorRepository.findById(response.id()))
				.get()
				.extracting(Author::getName, Author::getEmail)
				.containsExactly("Eduardo Meneses", "eduardo@example.com");
	}

	@Test
	void continuesIdentityGenerationAfterCreatingAuthorWithAssignedIdentifier() {
		this.jdbcTemplate.execute("ALTER TABLE authors ALTER COLUMN id RESTART WITH 1");

		AuthorResponse first = this.authorService.create(new AuthorRequest(null, "First Author", "first@example.com"));
		AuthorResponse fifth = this.authorService.create(new AuthorRequest(5L, "Fifth Author", "fifth@example.com"));
		AuthorResponse sixth = this.authorService.create(new AuthorRequest(null, "Sixth Author", "sixth@example.com"));

		assertThat(first.id()).isEqualTo(1L);
		assertThat(fifth.id()).isEqualTo(5L);
		assertThat(sixth.id()).isEqualTo(6L);
	}

	@Test
	void rejectsDuplicateName() {
		this.authorService.create(new AuthorRequest(null, "Eduardo Meneses", "first@example.com"));

		assertThatThrownBy(
				() -> this.authorService.create(new AuthorRequest(null, "Eduardo Meneses", "second@example.com")))
				.isInstanceOf(DataIntegrityViolationException.class);
		assertThat(this.authorRepository.count()).isEqualTo(1);
	}

	@Test
	void rejectsDuplicateEmail() {
		this.authorService.create(new AuthorRequest(null, "First Author", "eduardo@example.com"));

		assertThatThrownBy(
				() -> this.authorService.create(new AuthorRequest(null, "Second Author", "eduardo@example.com")))
				.isInstanceOf(DataIntegrityViolationException.class);
		assertThat(this.authorRepository.count()).isEqualTo(1);
	}
}

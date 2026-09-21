package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import jakarta.persistence.EntityNotFoundException;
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
	void resolvesAnAuthorThatBelongsToTheInitialDataset() {
		Author persisted = this.save(null, "Eduardo Meneses", "eduardo@example.com");

		Author resolved = this.authorService.findEntityById(persisted.getId());

		assertThat(resolved.getName()).isEqualTo("Eduardo Meneses");
		assertThat(resolved.getEmail()).isEqualTo("eduardo@example.com");
		assertThat(resolved.getCreatedAt()).isNotNull();
		assertThat(resolved.getUpdatedAt()).isAfterOrEqualTo(resolved.getCreatedAt());
	}

	@Test
	void failsWhenTheReferencedAuthorDoesNotExist() {
		assertThatThrownBy(() -> this.authorService.findEntityById(999L))
				.isInstanceOf(EntityNotFoundException.class)
				.hasMessage("Author not found: 999");
	}

	@Test
	void continuesIdentityGenerationAfterPersistingAuthorWithAssignedIdentifier() {
		this.jdbcTemplate.execute("ALTER TABLE authors ALTER COLUMN id RESTART WITH 1");

		Author first = this.save(null, "First Author", "first@example.com");
		Author fifth = this.save(5L, "Fifth Author", "fifth@example.com");
		Author sixth = this.save(null, "Sixth Author", "sixth@example.com");

		assertThat(first.getId()).isEqualTo(1L);
		assertThat(fifth.getId()).isEqualTo(5L);
		assertThat(sixth.getId()).isEqualTo(6L);
	}

	@Test
	void rejectsDuplicateName() {
		this.save(null, "Eduardo Meneses", "first@example.com");

		assertThatThrownBy(() -> this.save(null, "Eduardo Meneses", "second@example.com"))
				.isInstanceOf(DataIntegrityViolationException.class);
		assertThat(this.authorRepository.count()).isEqualTo(1);
	}

	@Test
	void rejectsDuplicateEmail() {
		this.save(null, "First Author", "eduardo@example.com");

		assertThatThrownBy(() -> this.save(null, "Second Author", "eduardo@example.com"))
				.isInstanceOf(DataIntegrityViolationException.class);
		assertThat(this.authorRepository.count()).isEqualTo(1);
	}

	private Author save(Long id, String name, String email) {
		return this.authorRepository.save(new Author(id, name, email));
	}
}

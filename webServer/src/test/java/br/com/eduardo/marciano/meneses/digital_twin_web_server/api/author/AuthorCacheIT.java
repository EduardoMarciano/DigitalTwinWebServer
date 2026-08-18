package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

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

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:author-cache;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=true",
		"application.cache.implementation=hibernate_second_level_cache"
})
class AuthorCacheIT {

	@Autowired
	private AuthorService authorService;

	@Autowired
	private AuthorRepository authorRepository;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@Autowired
	private PlatformTransactionManager transactionManager;

	private SessionFactory sessionFactory;
	private Statistics statistics;
	private Long authorId;

	@BeforeEach
	void prepareDatabaseAndCache() {
		this.authorRepository.deleteAll();
		this.authorId = this.authorService
				.create(new AuthorRequest(null, "Eduardo Meneses", "eduardo@example.com"))
				.id();
		this.sessionFactory = this.entityManagerFactory.unwrap(SessionFactory.class);
		this.sessionFactory.getCache().evictAllRegions();
		this.statistics = this.sessionFactory.getStatistics();
		this.statistics.clear();
	}

	@Test
	void servesAuthorFromTheAuthorRegionAcrossTransactions() {
		Author first = this.loadAuthor();
		Author second = this.loadAuthor();

		assertThat(first.getName()).isEqualTo("Eduardo Meneses");
		assertThat(second.getName()).isEqualTo("Eduardo Meneses");
		assertThat(this.statistics.getEntityLoadCount()).isEqualTo(1);
		assertThat(this.authorRegion().getMissCount()).isEqualTo(1);
		assertThat(this.authorRegion().getPutCount()).isEqualTo(1);
		assertThat(this.authorRegion().getHitCount()).isEqualTo(1);
	}

	@Test
	void refreshesTheAuthorRegionAfterTheAuthorIsRewritten() {
		this.loadAuthor();
		this.rename("Renamed Author");
		this.statistics.clear();

		Author reloaded = this.loadAuthor();

		assertThat(reloaded.getName()).isEqualTo("Renamed Author");
		assertThat(this.statistics.getEntityLoadCount()).isZero();
		assertThat(this.authorRegion().getHitCount()).isEqualTo(1);
		assertThat(this.authorRegion().getMissCount()).isZero();
	}

	private CacheRegionStatistics authorRegion() {
		return this.statistics.getDomainDataRegionStatistics("author");
	}

	private Author loadAuthor() {
		return this.inTransaction(() -> this.authorService.findEntityById(this.authorId));
	}

	private void rename(String name) {
		this.inTransaction(() -> {
			Author author = this.authorRepository.findById(this.authorId).orElseThrow();
			author.setName(name);
			return this.authorRepository.save(author);
		});
	}

	private <T> T inTransaction(java.util.function.Supplier<T> work) {
		return new TransactionTemplate(this.transactionManager).execute(status -> work.get());
	}
}

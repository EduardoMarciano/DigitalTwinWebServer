package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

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

import java.util.Set;
import java.util.function.Supplier;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:tag-cache;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=true",
		"application.cache.implementation=hibernate_second_level_cache"
})
class TagCacheIT {

	@Autowired
	private TagService tagService;

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@Autowired
	private PlatformTransactionManager transactionManager;

	private SessionFactory sessionFactory;
	private Statistics statistics;
	private Long tagId;

	@BeforeEach
	void prepareDatabaseAndCache() {
		this.tagRepository.deleteAll();
		this.tagId = this.tagService.create(new TagRequest(null, "spring-boot")).id();
		this.sessionFactory = this.entityManagerFactory.unwrap(SessionFactory.class);
		this.sessionFactory.getCache().evictAllRegions();
		this.statistics = this.sessionFactory.getStatistics();
		this.statistics.clear();
	}

	@Test
	void servesTagFromTheTagRegionAcrossTransactions() {
		Tag first = this.loadTagById();
		Tag second = this.loadTagById();

		assertThat(first.getName()).isEqualTo("spring-boot");
		assertThat(second.getName()).isEqualTo("spring-boot");
		assertThat(this.statistics.getEntityLoadCount()).isEqualTo(1);
		assertThat(this.tagRegion().getMissCount()).isEqualTo(1);
		assertThat(this.tagRegion().getPutCount()).isEqualTo(1);
		assertThat(this.tagRegion().getHitCount()).isEqualTo(1);
	}

	@Test
	void populatesTheTagRegionWhenAssociationsAreResolvedByRequestTags() {
		Set<Tag> resolved = this.inTransaction(
				() -> this.tagService.findEntitiesByRequestTags(Set.of(new TagRequest(this.tagId, null))));
		this.statistics.clear();

		Tag cached = this.loadTagById();

		assertThat(resolved).extracting(Tag::getName).containsExactly("spring-boot");
		assertThat(cached.getName()).isEqualTo("spring-boot");
		assertThat(this.statistics.getEntityLoadCount()).isZero();
		assertThat(this.tagRegion().getHitCount()).isEqualTo(1);
	}

	private CacheRegionStatistics tagRegion() {
		return this.statistics.getDomainDataRegionStatistics("tag");
	}

	private Tag loadTagById() {
		return this.inTransaction(() -> this.tagRepository.findById(this.tagId).orElseThrow());
	}

	private <T> T inTransaction(Supplier<T> work) {
		return new TransactionTemplate(this.transactionManager).execute(status -> work.get());
	}
}

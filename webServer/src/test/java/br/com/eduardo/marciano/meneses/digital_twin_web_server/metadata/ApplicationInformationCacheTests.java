package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation.ApplicationInformationRepository;
import jakarta.persistence.EntityManagerFactory;
import org.hibernate.SessionFactory;
import org.hibernate.stat.Statistics;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:application-cache;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.open-in-view=false",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=true",
		"application.cache.implementation=hibernate_second_level_cache"
})
class ApplicationInformationCacheTests {

	@Autowired
	private ApplicationInformationRepository applicationInformationRepository;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@Autowired
	private PlatformTransactionManager transactionManager;

	@Test
	void loadsLiquibaseSeedFromQueryAndEntityCachesAcrossTransactions() {
		SessionFactory sessionFactory = this.entityManagerFactory.unwrap(SessionFactory.class);
		Statistics statistics = sessionFactory.getStatistics();
		sessionFactory.getCache().evictAllRegions();
		statistics.clear();

		assertThat(this.loadApplicationName()).isEqualTo("digital-twin-web-server");
		assertThat(this.loadApplicationName()).isEqualTo("digital-twin-web-server");
		assertThat(this.loadApplicationNameById()).isEqualTo("digital-twin-web-server");

		assertThat(statistics.getEntityLoadCount()).isEqualTo(1);
		assertThat(statistics.getSecondLevelCacheMissCount()).isZero();
		assertThat(statistics.getSecondLevelCachePutCount()).isEqualTo(1);
		assertThat(statistics.getSecondLevelCacheHitCount()).isEqualTo(1);
		assertThat(statistics.getQueryCacheMissCount()).isEqualTo(1);
		assertThat(statistics.getQueryCachePutCount()).isEqualTo(1);
		assertThat(statistics.getQueryCacheHitCount()).isEqualTo(1);
	}

	private String loadApplicationName() {
		TransactionTemplate transaction = new TransactionTemplate(this.transactionManager);
		return transaction.execute(status -> this.applicationInformationRepository
				.findApplicationInformation()
				.orElseThrow()
				.getApplicationName());
	}

	private String loadApplicationNameById() {
		TransactionTemplate transaction = new TransactionTemplate(this.transactionManager);
		return transaction.execute(status -> this.applicationInformationRepository.findById(1L)
				.orElseThrow()
				.getApplicationName());
	}
}

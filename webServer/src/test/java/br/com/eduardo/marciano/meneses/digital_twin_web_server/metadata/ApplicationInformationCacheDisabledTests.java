package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation.ApplicationInformationRepository;
import jakarta.persistence.EntityManagerFactory;
import org.hibernate.engine.spi.SessionFactoryImplementor;
import org.hibernate.stat.Statistics;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:application-cache-disabled;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.open-in-view=false",
		"spring.jpa.properties.hibernate.generate_statistics=true",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class ApplicationInformationCacheDisabledTests {

	@Autowired
	private ApplicationInformationRepository applicationInformationRepository;

	@Autowired
	private EntityManagerFactory entityManagerFactory;

	@Autowired
	private PlatformTransactionManager transactionManager;

	@Test
	void bypassesQueryAndSecondLevelCachesAcrossTransactions() {
		SessionFactoryImplementor sessionFactory = this.entityManagerFactory
				.unwrap(SessionFactoryImplementor.class);
		Statistics statistics = sessionFactory.getStatistics();
		statistics.clear();

		assertThat(sessionFactory.getSessionFactoryOptions().isSecondLevelCacheEnabled()).isFalse();
		assertThat(sessionFactory.getSessionFactoryOptions().isQueryCacheEnabled()).isFalse();
		assertThat(this.loadApplicationName()).isEqualTo("digital-twin-web-server");
		assertThat(this.loadApplicationName()).isEqualTo("digital-twin-web-server");

		assertThat(statistics.getQueryExecutionCount()).isEqualTo(2);
		assertThat(statistics.getEntityLoadCount()).isEqualTo(2);
		assertThat(statistics.getSecondLevelCacheMissCount()).isZero();
		assertThat(statistics.getSecondLevelCachePutCount()).isZero();
		assertThat(statistics.getSecondLevelCacheHitCount()).isZero();
		assertThat(statistics.getQueryCacheMissCount()).isZero();
		assertThat(statistics.getQueryCachePutCount()).isZero();
		assertThat(statistics.getQueryCacheHitCount()).isZero();
	}

	private String loadApplicationName() {
		TransactionTemplate transaction = new TransactionTemplate(this.transactionManager);
		return transaction.execute(status -> this.applicationInformationRepository
				.findApplicationInformation()
				.orElseThrow()
				.getApplicationName());
	}
}

package br.com.eduardo.marciano.meneses.digital_twin_web_server.configuration;

import com.zaxxer.hikari.HikariDataSource;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.core.env.Environment;

import javax.sql.DataSource;
import java.sql.SQLException;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:capacity;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"application.cache.enabled=false",
		"application.cache.implementation=none"
})
class CapacityConfigurationIT {

	private static final int ACCEPT_COUNT = 100;
	private static final int MAXIMUM_POOL_SIZE = 4;
	private static final int MARIADB_MAX_CONNECTIONS = 151;
	private static final int MAXIMUM_REPLICAS = 3;

	@Autowired
	private DataSource dataSource;

	@Autowired
	private Environment environment;

	@Test
	void sizesTheConnectionPoolForEveryScenario() throws SQLException {
		HikariDataSource hikari = this.dataSource.unwrap(HikariDataSource.class);

		assertThat(hikari.getMaximumPoolSize()).isEqualTo(MAXIMUM_POOL_SIZE);
	}

	@Test
	void keepsEveryReplicaSetWithinTheDatabaseConnectionLimit() throws SQLException {
		HikariDataSource hikari = this.dataSource.unwrap(HikariDataSource.class);

		assertThat(hikari.getMaximumPoolSize() * MAXIMUM_REPLICAS)
				.isLessThan(MARIADB_MAX_CONNECTIONS);
	}

	@Test
	void keepsTheAcceptQueueMeasuredAsSufficient() {
		assertThat(this.environment.getProperty("server.tomcat.accept-count", Integer.class))
				.isEqualTo(ACCEPT_COUNT);
	}
}

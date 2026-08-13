package br.com.eduardo.marciano.meneses.digital_twin_web_server;

import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;

@SpringBootTest(properties = {
		"spring.datasource.url=jdbc:h2:mem:application-context;MODE=MariaDB;DB_CLOSE_DELAY=-1",
		"spring.datasource.driver-class-name=org.h2.Driver",
		"spring.datasource.username=sa",
		"spring.datasource.password=",
		"spring.jpa.open-in-view=false"
})
class DigitalTwinWebServerApplicationTests {

	@Test
	void contextLoads() {
	}

}

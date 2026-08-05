package br.com.eduardo.marciano.meneses.digital_twin_web_server;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationProperties;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

@SpringBootApplication
@EnableConfigurationProperties(ApplicationProperties.class)
public class DigitalTwinWebServerApplication {

	public static void main(String[] args) {
		SpringApplication.run(DigitalTwinWebServerApplication.class, args);
	}

}

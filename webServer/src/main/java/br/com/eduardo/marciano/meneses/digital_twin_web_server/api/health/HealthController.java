package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.health;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationProperties;
import java.time.Clock;
import java.time.OffsetDateTime;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/health")
public class HealthController {

	@Autowired
	private Clock clock;

	@Autowired
	private ApplicationProperties applicationProperties;

	@GetMapping
	public HealthResponse health() {
		return new HealthResponse(
				"UP",
				OffsetDateTime.now(this.clock),
				this.applicationProperties.application().metadata().name()
		);
	}
}

package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.health

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation.ApplicationInformation
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation.ApplicationInformationService
import org.springframework.http.ResponseEntity
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.Clock
import java.time.Instant
import java.time.OffsetDateTime
import java.time.ZoneOffset

class HealthControllerUnit extends Specification {

	private ApplicationInformationService applicationInformationService = Mock()
	private Clock clock = Clock.fixed(Instant.parse("2026-08-16T12:00:00Z"), ZoneOffset.UTC)
	private HealthController controller = new HealthController()

	def setup() {
		ReflectionTestUtils.setField(this.controller, "clock", this.clock)
		ReflectionTestUtils.setField(
				this.controller,
				"ApplicationInformationService",
				this.applicationInformationService
		)
	}

	def "returns health and persisted application information"() {
		given:
		ApplicationInformation information = Mock()

		when:
		ResponseEntity<HealthResponse> response = this.controller.health()

		then:
		1 * this.applicationInformationService.getApplicationInformation() >> information
		1 * information.getApplicationName() >> "digital-twin-web-server"
		response.statusCode.value() == 200
		response.body == new HealthResponse(
				"UP",
				OffsetDateTime.parse("2026-08-16T12:00:00Z"),
				"digital-twin-web-server"
		)
	}

	def "returns down when application information does not exist"() {
		when:
		ResponseEntity<HealthResponse> response = this.controller.health()

		then:
		1 * this.applicationInformationService.getApplicationInformation() >> null
		response.statusCode.value() == 503
		response.body == new HealthResponse(
				"DOWN",
				OffsetDateTime.parse("2026-08-16T12:00:00Z"),
				""
		)
	}
}

package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata

import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class ApplicationInformationServiceSpec extends Specification {

	private ApplicationInformationRepository applicationInformationRepository = Mock()
	private ApplicationInformationService service = new ApplicationInformationService()
	private ApplicationProperties applicationProperties = new ApplicationProperties(
			new ApplicationProperties.Application(
					new ApplicationProperties.Metadata("digital-twin-web-server"),
					new ApplicationProperties.Cache(false, "none")
			),
			null
	)

	def setup() {
		ReflectionTestUtils.setField(
				this.service,
				"applicationInformationRepository",
				this.applicationInformationRepository
		)
		ReflectionTestUtils.setField(this.service, "applicationProperties", this.applicationProperties)
	}

	def "loads the singleton application information"() {
		given:
		ApplicationInformation information = Mock()

		when:
		ApplicationInformation result = this.service.getApplicationInformation()

		then:
		1 * this.applicationInformationRepository.findByApplicationName("digital-twin-web-server") >>
				Optional.of(information)
		result.is(information)
	}

	def "rejects a missing Liquibase seed"() {
		when:
		this.service.getApplicationInformation()

		then:
		1 * this.applicationInformationRepository.findByApplicationName("digital-twin-web-server") >>
				Optional.empty()
		IllegalStateException exception = thrown()
		exception.message == "Application information with name digital-twin-web-server was not found"
	}
}

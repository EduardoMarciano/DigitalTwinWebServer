package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation

import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class ApplicationInformationServiceSpec extends Specification {

	private ApplicationInformationRepository applicationInformationRepository = Mock()
	private ApplicationInformationService service = new ApplicationInformationService()

	def setup() {
		ReflectionTestUtils.setField(
				this.service,
				"applicationInformationRepository",
				this.applicationInformationRepository
		)
	}

	def "loads the singleton application information"() {
		given:
		ApplicationInformation information = Mock()

		when:
		ApplicationInformation result = this.service.getApplicationInformation()

		then:
		1 * this.applicationInformationRepository.findApplicationInformation() >>
				Optional.of(information)
		result.is(information)
	}

	def "returns null when the Liquibase seed is missing"() {
		when:
		ApplicationInformation result = this.service.getApplicationInformation()

		then:
		1 * this.applicationInformationRepository.findApplicationInformation() >> Optional.empty()
		result == null
	}
}

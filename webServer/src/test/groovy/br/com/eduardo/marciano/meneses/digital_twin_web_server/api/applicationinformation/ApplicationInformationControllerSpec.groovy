package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation

import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationInformation
import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationInformationService
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class ApplicationInformationControllerSpec extends Specification {

	private ApplicationInformationService applicationInformationService = Mock()
	private ApplicationInformationController controller = new ApplicationInformationController()

	def setup() {
		ReflectionTestUtils.setField(
				this.controller,
				"applicationInformationService",
				this.applicationInformationService
		)
	}

	def "returns the persisted application information"() {
		given:
		ApplicationInformation information = Mock()

		when:
		ApplicationInformationResponse response = this.controller.applicationInformation()

		then:
		1 * this.applicationInformationService.getApplicationInformation() >> information
		1 * information.getId() >> 1L
		1 * information.getApplicationName() >> "digital-twin-web-server"
		response.id() == 1L
		response.applicationName() == "digital-twin-web-server"
	}
}

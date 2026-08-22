package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.error

import jakarta.persistence.EntityNotFoundException
import org.springframework.http.ResponseEntity
import spock.lang.Specification

class ApiExceptionHandlerUnit extends Specification {

	private ApiExceptionHandler handler = new ApiExceptionHandler()

	def "returns bad request with the entity-not-found message"() {
		given:
		EntityNotFoundException exception = new EntityNotFoundException("Comment was not found: 99")

		when:
		ResponseEntity<ApiErrorResponse> response = this.handler.handleEntityNotFound(exception)

		then:
		response.statusCode.value() == 400
		response.body == new ApiErrorResponse("Comment was not found: 99")
	}
}

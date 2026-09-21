package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.error

import jakarta.persistence.EntityNotFoundException
import org.springframework.http.ResponseEntity
import spock.lang.Specification

import java.sql.SQLException

class ApiExceptionHandlerUnit extends Specification {

	private ApiExceptionHandler handler = new ApiExceptionHandler()

	def "returns not found with the entity-not-found message"() {
		given:
		EntityNotFoundException exception = new EntityNotFoundException("Comment was not found: 99")

		when:
		ResponseEntity<ApiErrorResponse> response = this.handler.handleEntityNotFound(exception)

		then:
		response.statusCode.value() == 404
		response.body == new ApiErrorResponse("Comment was not found: 99")
	}

	def "returns bad request for an invalid argument"() {
		given:
		IllegalArgumentException exception = new IllegalArgumentException("A creation request cannot provide an id")

		when:
		ResponseEntity<ApiErrorResponse> response = this.handler.handleInvalidArgument(exception)

		then:
		response.statusCode.value() == 400
		response.body == new ApiErrorResponse("A creation request cannot provide an id")
	}

	def "returns conflict for an optimistic locking failure"() {
		when:
		ResponseEntity<ApiErrorResponse> response = this.handler.handleOptimisticLockConflict()

		then:
		response.statusCode.value() == 409
		response.body == new ApiErrorResponse(
				"Concurrent modification detected. The resource was changed or removed by another request.")
	}

	def "returns conflict for MariaDB record-changed error"() {
		given:
		SQLException exception = new SQLException("Record changed", "HY000", 1020)

		when:
		ResponseEntity<ApiErrorResponse> response = this.handler.handleSqlException(exception)

		then:
		response.statusCode.value() == 409
		response.body == new ApiErrorResponse(
				"Concurrent modification detected. The resource was changed or removed by another request.")
	}

}

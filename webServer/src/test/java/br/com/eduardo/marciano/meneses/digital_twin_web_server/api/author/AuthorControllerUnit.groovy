package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author

import org.springframework.http.ResponseEntity
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class AuthorControllerUnit extends Specification {

	private AuthorService authorService = Mock()
	private AuthorController controller = new AuthorController()

	def setup() {
		ReflectionTestUtils.setField(this.controller, "authorService", this.authorService)
	}

	def "creates an author"() {
		given:
		AuthorRequest request = new AuthorRequest(null, "eduardo", "eduardo@example.com")
		AuthorResponse serviceResponse = new AuthorResponse(
				1L,
				"eduardo",
				"eduardo@example.com",
				LocalDateTime.parse("2026-08-16T18:00:00"),
				LocalDateTime.parse("2026-08-16T18:00:01")
		)

		when:
		ResponseEntity<AuthorResponse> response = this.controller.create(request)

		then:
		1 * this.authorService.create(request) >> serviceResponse
		response.statusCode.value() == 200
		response.body == serviceResponse
	}

	def "returns an empty successful response when the request is null"() {
		when:
		ResponseEntity<AuthorResponse> response = this.controller.create(null)

		then:
		0 * this.authorService._
		response.statusCode.value() == 200
		response.body == null
	}
}

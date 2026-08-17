package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment

import org.springframework.http.ResponseEntity
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class CommentControllerUnit extends Specification {

	private CommentService commentService = Mock()
	private CommentController controller = new CommentController()

	def setup() {
		ReflectionTestUtils.setField(this.controller, "commentService", this.commentService)
	}

	def "delegates comment endpoints to the service"() {
		given:
		CommentRequest request = new CommentRequest(1L, "Comment body", 1L, 1L)
		CommentResponse serviceResponse = new CommentResponse(
				1L,
				"Comment body",
				1L,
				1L,
				LocalDateTime.parse("2026-08-16T18:00:00"),
				LocalDateTime.parse("2026-08-16T18:00:01")
		)

		when:
		ResponseEntity<?> findResponse = this.controller.findByArticleId(1L)
		ResponseEntity<?> createResponse = this.controller.create(request)
		ResponseEntity<?> replaceResponse = this.controller.replace(request)
		ResponseEntity<?> updateResponse = this.controller.update(request)
		ResponseEntity<?> deleteResponse = this.controller.delete(1L)

		then:
		1 * this.commentService.findByArticleId(1L) >> [serviceResponse]
		1 * this.commentService.create(request) >> serviceResponse
		1 * this.commentService.replace(request) >> serviceResponse
		1 * this.commentService.update(request) >> serviceResponse
		1 * this.commentService.delete(1L)
		findResponse.body == [serviceResponse]
		createResponse.body == serviceResponse
		replaceResponse.body == serviceResponse
		updateResponse.body == serviceResponse
		deleteResponse.statusCode.value() == 204
	}

	def "returns an empty successful response when a mutation request is null"() {
		when:
		ResponseEntity<?> response = this.controller."$operation"(null)

		then:
		0 * this.commentService._
		response.statusCode.value() == 200
		response.body == null

		where:
		operation << ["create", "replace", "update"]
	}
}

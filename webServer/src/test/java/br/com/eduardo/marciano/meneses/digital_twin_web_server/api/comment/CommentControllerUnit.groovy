package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest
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
		CommentRequest createRequest = new CommentRequest(
				null, "Comment body", new AuthorRequest(1L, null, null), new ArticleRequest(1L, null, null, null, null, null, null))
		CommentRequest request = new CommentRequest(
				1L, "Comment body", new AuthorRequest(1L, null, null), new ArticleRequest(1L, null, null, null, null, null, null))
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
		ResponseEntity<?> createResponse = this.controller.create(createRequest)
		ResponseEntity<?> replaceResponse = this.controller.replace(request)
		ResponseEntity<?> updateResponse = this.controller.update(request)
		ResponseEntity<?> deleteResponse = this.controller.delete(1L)

		then:
		1 * this.commentService.findByArticleId(1L) >> [serviceResponse]
		1 * this.commentService.create(createRequest) >> serviceResponse
		1 * this.commentService.replace(request) >> serviceResponse
		1 * this.commentService.update(request) >> serviceResponse
		1 * this.commentService.delete(1L)
		findResponse.body == [serviceResponse]
		createResponse.body == serviceResponse
		replaceResponse.body == serviceResponse
		updateResponse.body == serviceResponse
		deleteResponse.statusCode.value() == 204
	}

	def "rejects creation requests with an assigned identifier"() {
		given:
		CommentRequest request = new CommentRequest(1L, "Comment body", null, null)

		when:
		this.controller.create(request)

		then:
		0 * this.commentService._
		IllegalArgumentException exception = thrown()
		exception.message == "A creation request cannot provide an id"
	}

	def "rejects #method requests without an identifier"() {
		given:
		CommentRequest request = new CommentRequest(
				null, "Comment body", new AuthorRequest(1L, null, null), new ArticleRequest(1L, null, null, null, null, null, null))

		when:
		this.controller."$method"(request)

		then:
		0 * this.commentService._
		IllegalArgumentException exception = thrown()
		exception.message == "This request must provide the comment id"

		where:
		method << ["replace", "update"]
	}
}

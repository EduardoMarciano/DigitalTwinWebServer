package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagResponse
import org.springframework.data.domain.PageImpl
import org.springframework.data.domain.PageRequest
import org.springframework.http.ResponseEntity
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class ArticleControllerUnit extends Specification {

	private ArticleService articleService = Mock()
	private ArticleController controller = new ArticleController()

	def setup() {
		ReflectionTestUtils.setField(this.controller, "articleService", this.articleService)
	}

	def "delegates every article endpoint to the service"() {
		given:
		ArticleRequest createRequest = request(null)
		ArticleRequest articleRequest = request(1L)
		ArticleRequest searchRequest = request(null)
		PageRequest pageable = PageRequest.of(0, 20)
		ArticleResponse serviceResponse = response()
		PageImpl<ArticleResponse> page = new PageImpl<>([serviceResponse], pageable, 1)

		when:
		ResponseEntity<?> findAllResponse = this.controller.findAll(pageable)
		ResponseEntity<?> findByIdResponse = this.controller.findById(1L)
		ResponseEntity<?> searchResponse = this.controller.search(searchRequest, pageable)
		ResponseEntity<?> createResponse = this.controller.create(createRequest)
		ResponseEntity<?> replaceResponse = this.controller.replace(articleRequest)
		ResponseEntity<?> updateResponse = this.controller.update(articleRequest)
		ResponseEntity<?> deleteResponse = this.controller.delete(1L)

		then:
		1 * this.articleService.findAll(pageable) >> page
		1 * this.articleService.findById(1L) >> serviceResponse
		1 * this.articleService.search(searchRequest, pageable) >> page
		1 * this.articleService.create(createRequest) >> serviceResponse
		1 * this.articleService.replace(articleRequest) >> serviceResponse
		1 * this.articleService.update(articleRequest) >> serviceResponse
		1 * this.articleService.delete(1L)
		findAllResponse.body == page
		findByIdResponse.body == serviceResponse
		searchResponse.body == page
		createResponse.body == serviceResponse
		replaceResponse.body == serviceResponse
		updateResponse.body == serviceResponse
		deleteResponse.statusCode.value() == 204
	}

	def "delegates a null search request to the service"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		PageImpl<ArticleResponse> page = new PageImpl<>([], pageable, 0)

		when:
		ResponseEntity<?> response = this.controller.search(null, pageable)

		then:
		1 * this.articleService.search(null, pageable) >> page
		response.statusCode.value() == 200
		response.body == page
	}

	def "rejects creation requests with an assigned identifier"() {
		given:
		ArticleRequest request = request(1L)

		when:
		this.controller.create(request)

		then:
		0 * this.articleService._
		IllegalArgumentException exception = thrown()
		exception.message == "A creation request cannot provide an id"
	}

	private static ArticleRequest request(Long id) {
		return new ArticleRequest(
				id,
				"article-slug",
				"Article title",
				"Article description",
				"Article body",
				new AuthorRequest(1L, null, null),
				[new TagRequest(2L, "spring-boot")] as Set)
	}

	private static ArticleResponse response() {
		return new ArticleResponse(
				1L,
				"article-slug",
				"Article title",
				"Article description",
				"Article body",
				1L,
				[new TagResponse(2L, "spring-boot", Set.of(1L))] as Set,
				LocalDateTime.parse("2026-08-16T18:00:00"),
				LocalDateTime.parse("2026-08-16T18:00:01"))
	}
}

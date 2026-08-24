package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag

import org.springframework.http.ResponseEntity
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class TagControllerUnit extends Specification {

	private TagService tagService = Mock()
	private TagController controller = new TagController()

	def setup() {
		ReflectionTestUtils.setField(this.controller, "tagService", this.tagService)
	}

	def "creates a tag"() {
		given:
		TagRequest request = new TagRequest(null, "spring-boot")
		TagResponse serviceResponse = new TagResponse(1L, "spring-boot", Set.of())

		when:
		ResponseEntity<TagResponse> response = this.controller.create(request)

		then:
		1 * this.tagService.create(request) >> serviceResponse
		response.statusCode.value() == 200
		response.body == serviceResponse
	}

	def "delegates a null request to the service"() {
		when:
		ResponseEntity<TagResponse> response = this.controller.create(null)

		then:
		1 * this.tagService.create(null) >> null
		response.statusCode.value() == 200
		response.body == null
	}

	def "lists the articles linked to a tag"() {
		given:
		TagResponse serviceResponse = new TagResponse(1L, "tag", Set.of(10L))

		when:
		ResponseEntity<TagResponse> response = this.controller.findArticles(1L)

		then:
		1 * this.tagService.findArticlesByTagId(1L) >> serviceResponse
		response.statusCode.value() == 200
		response.body == serviceResponse
	}

	def "updates a tag name"() {
		given:
		TagRequest request = new TagRequest(null, "analysis-0001")
		TagResponse serviceResponse = new TagResponse(1L, "analysis-0001", Set.of(10L))

		when:
		ResponseEntity<TagResponse> response =
				this.controller.update(1L, request)

		then:
		1 * this.tagService.update(1L, request) >> serviceResponse
		response.statusCode.value() == 200
		response.body == serviceResponse
	}
}

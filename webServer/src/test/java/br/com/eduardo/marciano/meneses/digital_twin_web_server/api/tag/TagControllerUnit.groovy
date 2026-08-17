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
		TagResponse serviceResponse = new TagResponse(1L, "spring-boot")

		when:
		ResponseEntity<TagResponse> response = this.controller.create(request)

		then:
		1 * this.tagService.create(request) >> serviceResponse
		response.statusCode.value() == 200
		response.body == serviceResponse
	}

	def "returns an empty successful response when the request is null"() {
		when:
		ResponseEntity<TagResponse> response = this.controller.create(null)

		then:
		0 * this.tagService._
		response.statusCode.value() == 200
		response.body == null
	}
}

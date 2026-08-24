package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag

import org.springframework.data.domain.PageImpl
import org.springframework.data.domain.PageRequest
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

	def "delegates a null request to the service"() {
		when:
		ResponseEntity<TagResponse> response = this.controller.create(null)

		then:
		1 * this.tagService.create(null) >> null
		response.statusCode.value() == 200
		response.body == null
	}

	def "lists tags"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		TagResponse serviceResponse = new TagResponse(1L, "tag")
		PageImpl<TagResponse> page = new PageImpl<>([serviceResponse], pageable, 1)

		when:
		ResponseEntity<?> response = this.controller.findAll(pageable)

		then:
		1 * this.tagService.findAll(pageable) >> page
		response.statusCode.value() == 200
		response.body == page
	}

	def "updates a tag name"() {
		given:
		TagRequest request = new TagRequest(null, "analysis-0001")
		TagResponse serviceResponse = new TagResponse(1L, "analysis-0001")

		when:
		ResponseEntity<TagResponse> response =
				this.controller.update(1L, request)

		then:
		1 * this.tagService.update(1L, request) >> serviceResponse
		response.statusCode.value() == 200
		response.body == serviceResponse
	}
}

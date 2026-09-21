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
}

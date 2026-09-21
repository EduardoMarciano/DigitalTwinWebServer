package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag

import org.springframework.data.domain.PageImpl
import org.springframework.data.domain.PageRequest
import org.springframework.data.domain.Page
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class TagServiceUnit extends Specification {

	private TagRepository tagRepository = Mock()
	private TagService service = new TagService()

	def setup() {
		ReflectionTestUtils.setField(this.service, "tagRepository", this.tagRepository)
		ReflectionTestUtils.setField(this.service, "tagConverter", new TagConverter())
	}

	def "converts every tag of the requested page"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		Tag tag = new Tag(id: 1L, name: "spring-boot")

		when:
		Page<TagResponse> response = this.service.findAll(pageable)

		then:
		1 * this.tagRepository.findAll(pageable) >> new PageImpl<>([tag], pageable, 1)
		response.content == [new TagResponse(1L, "spring-boot")]
	}

	def "returns an empty page when no tag exists"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)

		when:
		Page<TagResponse> response = this.service.findAll(pageable)

		then:
		1 * this.tagRepository.findAll(pageable) >> new PageImpl<>([], pageable, 0)
		response.content.isEmpty()
	}
}

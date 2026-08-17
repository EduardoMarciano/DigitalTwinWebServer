package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag

import org.springframework.dao.DataIntegrityViolationException
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class TagServiceUnit extends Specification {

	private TagRepository tagRepository = Mock()
	private TagService service = new TagService()

	def setup() {
		ReflectionTestUtils.setField(this.service, "tagRepository", this.tagRepository)
		ReflectionTestUtils.setField(this.service, "tagConverter", new TagConverter())
	}

	def "creates a tag and returns its response"() {
		given:
		TagRequest request = new TagRequest(null, "spring-boot")
		Tag savedTag = new Tag(id: 1L, name: "spring-boot")

		when:
		TagResponse response = this.service.create(request)

		then:
		1 * this.tagRepository.save({ Tag tag -> tag.id == null && tag.name == request.name() }) >> savedTag
		response == new TagResponse(1L, "spring-boot")
	}

	def "propagates repository failures"() {
		given:
		TagRequest request = new TagRequest(null, "spring-boot")
		DataIntegrityViolationException failure = new DataIntegrityViolationException("duplicate tag")

		when:
		this.service.create(request)

		then:
		1 * this.tagRepository.save(_ as Tag) >> { throw failure }
		DataIntegrityViolationException thrownFailure = thrown()
		thrownFailure.is(failure)
	}

	def "returns no tags when ids are absent"() {
		when:
		Set<Tag> tags = this.service.findEntitiesByIds(ids)

		then:
		0 * this.tagRepository._
		tags.isEmpty()

		where:
		ids << [null, Set.of()]
	}
}

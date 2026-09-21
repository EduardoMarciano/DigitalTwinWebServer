package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author

import jakarta.persistence.EntityNotFoundException
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class AuthorServiceUnit extends Specification {

	private AuthorRepository authorRepository = Mock()
	private AuthorService service = new AuthorService()

	def setup() {
		ReflectionTestUtils.setField(this.service, "authorRepository", this.authorRepository)
	}

	def "finds an author entity by identifier"() {
		given:
		Author author = new Author(1L)

		when:
		Author response = this.service.findEntityById(1L)

		then:
		1 * this.authorRepository.findById(1L) >> Optional.of(author)
		response.is(author)
	}

	def "fails when a required author does not exist"() {
		when:
		this.service.findEntityById(id)

		then:
		expectedInteraction * this.authorRepository.findById(id) >> Optional.empty()
		EntityNotFoundException exception = thrown()
		exception.message == "Author not found: ${id}"

		where:
		id   | expectedInteraction
		99L  | 1
		null | 0
	}

	def "resolves an author from a request that carries an identifier"() {
		given:
		Author author = new Author(1L)

		when:
		Author response = this.service.findEntityByRequestAuthor(new AuthorRequest(1L, null, null))

		then:
		1 * this.authorRepository.findById(1L) >> Optional.of(author)
		response.is(author)
	}

	def "resolves no author when the request does not reference one"() {
		when:
		Author response = this.service.findEntityByRequestAuthor(request)

		then:
		0 * this.authorRepository.findById(_)
		response == null

		where:
		request << [null, new AuthorRequest(null, "eduardo", "eduardo@example.com")]
	}
}

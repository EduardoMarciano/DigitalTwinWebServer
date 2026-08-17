package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author

import jakarta.persistence.EntityNotFoundException
import org.springframework.dao.DataIntegrityViolationException
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class AuthorServiceUnit extends Specification {

	private AuthorRepository authorRepository = Mock()
	private AuthorService service = new AuthorService()

	def setup() {
		ReflectionTestUtils.setField(this.service, "authorRepository", this.authorRepository)
		ReflectionTestUtils.setField(this.service, "authorConverter", new AuthorConverter())
	}

	def "creates an author and returns its response"() {
		given:
		AuthorRequest request = new AuthorRequest(null, "eduardo", "eduardo@example.com")
		LocalDateTime createdAt = LocalDateTime.parse("2026-08-16T18:00:00")
		LocalDateTime updatedAt = LocalDateTime.parse("2026-08-16T18:00:01")
		Author savedAuthor = new Author(
				id: 1L,
				name: request.name(),
				email: request.email(),
				createdAt: createdAt,
				updatedAt: updatedAt
		)

		when:
		AuthorResponse response = this.service.create(request)

		then:
		1 * this.authorRepository.save({ Author author ->
			author.id == null && author.name == request.name() && author.email == request.email()
		}) >> savedAuthor
		response == new AuthorResponse(1L, "eduardo", "eduardo@example.com", createdAt, updatedAt)
	}

	def "propagates repository failures without returning a response"() {
		given:
		AuthorRequest request = new AuthorRequest(null, "eduardo", "eduardo@example.com")
		DataIntegrityViolationException failure = new DataIntegrityViolationException("duplicate author")

		when:
		this.service.create(request)

		then:
		1 * this.authorRepository.save({ Author author ->
			author.name == request.name() && author.email == request.email()
		}) >> { throw failure }
		DataIntegrityViolationException thrownFailure = thrown()
		thrownFailure.is(failure)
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
}

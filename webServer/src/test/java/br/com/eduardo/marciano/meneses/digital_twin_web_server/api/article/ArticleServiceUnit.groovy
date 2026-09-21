package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagConverter
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest
import jakarta.persistence.EntityNotFoundException
import org.springframework.data.domain.PageImpl
import org.springframework.data.domain.PageRequest
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class ArticleServiceUnit extends Specification {

	private ArticleRepository articleRepository = Mock()
	private TagConverter tagConverter = new TagConverter()
	private ArticleService service = new ArticleService()

	def setup() {
		ArticleConverter articleConverter = new ArticleConverter()
		ReflectionTestUtils.setField(articleConverter, "tagConverter", this.tagConverter)
		ReflectionTestUtils.setField(this.service, "articleRepository", this.articleRepository)
		ReflectionTestUtils.setField(this.service, "articleConverter", articleConverter)
	}

	def "lists and converts every article in a page"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		Article article = article()

		when:
		def response = this.service.findAll(pageable)

		then:
		1 * this.articleRepository.findAll(pageable) >> new PageImpl<>([article], pageable, 1)
		response.content*.id() == [3L]
	}

	def "returns the article or null when looking it up"() {
		when:
		ArticleResponse response = this.service.findById(id)

		then:
		expectedInteraction * this.articleRepository.findById(id) >> repositoryResponse
		response?.id() == expectedId

		where:
		id   | expectedInteraction | repositoryResponse     | expectedId
		3L   | 1                   | Optional.of(article()) | 3L
		99L  | 1                   | Optional.empty()       | null
	}

	def "returns the article entity when it is required by another service"() {
		given:
		Article article = article()

		when:
		Article result = this.service.findEntityById(3L)

		then:
		1 * this.articleRepository.findById(3L) >> Optional.of(article)
		result.is(article)
	}

	def "fails when another service requires an unknown article"() {
		when:
		this.service.findEntityById(id)

		then:
		expectedInteraction * this.articleRepository.findById(id) >> Optional.empty()
		EntityNotFoundException exception = thrown()
		exception.message == "Article not found: ${id}"

		where:
		id   | expectedInteraction
		99L  | 1
	}

	def "searches using nested relation identifiers and ignores incomplete tags"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		ArticleRequest request = new ArticleRequest(
				3L,
				"article-slug",
				"title",
				"description",
				"body",
				new AuthorRequest(1L, null, null),
				[new TagRequest(2L, null), new TagRequest(null, null), null] as Set)

		when:
		def response = this.service.search(request, pageable)

		then:
		1 * this.articleRepository.search(
				3L, "article-slug", "title", "description", "body", 1L, true, [2L] as Set, pageable) >>
				new PageImpl<>([article()], pageable, 1)
		response.content*.id() == [3L]
	}

	def "searches without relation filters when author and tags are absent"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		ArticleRequest request = new ArticleRequest(null, null, null, null, null, null, null)

		when:
		def response = this.service.search(request, pageable)

		then:
		1 * this.articleRepository.search(
				null, null, null, null, null, null, false, Set.of(), pageable) >>
				new PageImpl<>([], pageable, 0)
		response.isEmpty()
	}

	def "converts an article without tags into an empty tag set"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		Article article = article()
		article.tags = null
		article.author = null

		when:
		def response = this.service.findAll(pageable)

		then:
		1 * this.articleRepository.findAll(pageable) >> new PageImpl<>([article], pageable, 1)
		response.content*.tags() == [[] as Set]
		response.content*.authorId() == [null]
	}

	private static Article article() {
		return new Article(
				id: 3L,
				slug: "article-slug",
				title: "Article title",
				description: "Article description",
				body: "Article body",
				author: new Author(1L),
				tags: [new Tag(2L, "spring-boot")] as Set,
				createdAt: LocalDateTime.parse("2026-08-16T18:00:00"),
				updatedAt: LocalDateTime.parse("2026-08-16T18:00:01")
		)
	}
}
